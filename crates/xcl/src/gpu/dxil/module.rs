//! A DXIL module in memory (an LLVM 3.7 module restricted to what DXIL uses)
//! and its serialisation to bitcode.
//!
//! The module holds one defined function (the entry point) plus declarations
//! (`dx.op.*` intrinsics). Values are symbolic while the module is built
//! ([`Value`]) and numbered when written, in LLVM's order: global variables,
//! functions, module-level constants, then the entry's instruction results.
//! All constants live at module level, which LLVM permits and keeps function
//! bodies simple.
//!
//! Record layouts follow LLVM 3.7's `LLVMBitCodes.h` / `BitcodeWriter.cpp`
//! (University of Illinois/NCSA licence), checked against DXC's own output.

use std::collections::HashMap;

use super::bitstream::{is_char6, signed, AbbrevOp, BitWriter};

mod opt;
#[cfg(test)]
pub(crate) use opt::NO_SELECT_FOLD;
pub(super) mod split;

// ---------------------------------------------------------------- types

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Label,
    Metadata,
    Half,
    Float,
    Double,
    Int(u32),
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u64, Ty),
    Func(Ty, Vec<Ty>),
}

// --------------------------------------------------------------- values

/// A value: global variable, function, module constant or instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Value {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstDef {
    /// Sign-extended to 64 bits from the type's width.
    Int(Ty, i64),
    /// Raw IEEE bits of the type's width.
    Float(Ty, u64),
    Undef(Ty),
    Null(Ty),
    Aggregate(Ty, Vec<Value>),
    /// Packed `i32` constant array (`CST_CODE_DATA = 22`), avoiding per-element `CST_CODE_INTEGER`
    /// interning for large lookup tables (e.g. `compact.rs`).
    DataI32(Ty, Vec<u32>),
}

#[derive(Clone)]
struct FuncDecl {
    name: String,
    ty: Ty,
    attrs: FnAttrs,
    defined: bool,
    helper_body: Option<Box<HelperBody>>,
}

pub(super) const FMAD_WORDS: &str = "xcl.fmad.words";
pub(super) const FORMAT_ENCODER: &str = "xcl.fmt.encode";
const CARRIED_READ_WINDOW: &str = "xcl.read.carry";
pub(super) const RAW_HEAP_QUAD: &str = "xcl.raw.word4";
const SCALAR_HEAP_WORD: &str = "xcl.sbuf.word";
const SCALAR_HEAP_PAIR: &str = "xcl.sbuf.word2";
const SCALAR_HEAP_QUAD: &str = "xcl.sbuf.word4";

fn scalar_load_name(width: u32) -> &'static str {
    match width {
        1 => SCALAR_HEAP_WORD,
        2 => SCALAR_HEAP_PAIR,
        4 => SCALAR_HEAP_QUAD,
        _ => unreachable!("unsupported shared load width"),
    }
}
const BARRIER_ARRIVE: &str = "xcl.barrier.arrive";
const SPIN_WAIT: &str = "xcl.spin.wait";
/// `Module::spin_wait`'s status: the exchange failed (latched in the sign bit).
pub(super) const SPIN_FAILED: u32 = 0x8000_0000;
/// `Module::spin_wait`'s status: this half's own wait ran to the spin bound (a failure too).
pub(super) const SPIN_TIMED_OUT: u32 = 0x8000_0001;
/// A spin counter's bit 30: the half left the program (`Lw::spin_exchange_exit`); the count is
/// the low 30 bits (`SPIN_COUNT`).
pub(super) const SPIN_EXITED: u32 = 0x4000_0000;
pub(super) const SPIN_COUNT: u32 = 0x3FFF_FFFF;

/// An internal function with instructions in block order and a final value return.
/// Its SSA numbers count arguments first, then non-void instructions.
#[derive(Clone)]
struct HelperBody {
    blocks: usize,
    args: u32,
    instructions: Vec<InstDef>,
    result: Value,
}

/// Function attribute sets DXIL intrinsics use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FnAttrs {
    None,
    /// `nounwind readnone`
    ReadNone,
    /// `nounwind readonly`
    ReadOnly,
    /// `nounwind`
    NoUnwind,
    /// `noduplicate nounwind` (barriers)
    NoDuplicate,
}

impl FnAttrs {
    /// Index into the PARAMATTR table (+1; 0 = none).
    fn index(self) -> u64 {
        match self {
            FnAttrs::None => 0,
            FnAttrs::ReadNone => 1,
            FnAttrs::ReadOnly => 2,
            FnAttrs::NoUnwind => 3,
            FnAttrs::NoDuplicate => 4,
        }
    }
}

#[derive(Clone)]
struct GlobalDef {
    name: String,
    /// Value type (the global itself is a pointer to it).
    ty: Ty,
    ptr: Ty,
    addrspace: u32,
    init: Option<Value>,
    constant: bool,
    align: u32,
}

// --------------------------------------------------------- instructions

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Block(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    SRem = 6,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CastOp {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FPToUI = 3,
    FPToSI = 4,
    UIToFP = 5,
    SIToFP = 6,
    FPTrunc = 7,
    FPExt = 8,
    BitCast = 11,
}

/// Comparison predicates (LLVM `CmpInst::Predicate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pred {
    FFalse = 0,
    FOEq = 1,
    FOGt = 2,
    FOGe = 3,
    FOLt = 4,
    FOLe = 5,
    FONe = 6,
    FOrd = 7,
    FUno = 8,
    FUEq = 9,
    FUGt = 10,
    FUGe = 11,
    FULt = 12,
    FULe = 13,
    FUNe = 14,
    FTrue = 15,
    Eq = 32,
    Ne = 33,
    UGt = 34,
    UGe = 35,
    ULt = 36,
    ULe = 37,
    SGt = 38,
    SGe = 39,
    SLt = 40,
    SLe = 41,
}

/// LLVM atomicrmw operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RmwOp {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Nand = 4,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) enum Op {
    Bin(BinOp, Value, Value, u64),
    Cast(CastOp, Value, Ty),
    Cmp(Pred, Value, Value),
    Select(Value, Value, Value),
    Extract(Value, u32),
    Call(u32, Vec<Value>),
    Phi(Vec<(Value, Block)>),
    Load(Value, u32),
    /// Load a private output slot immediately after the call that wrote it.
    CallOutput { ptr: Value, call: Value },
    Store(Value, Value, u32),
    Gep(Value, Vec<Value>),
    AtomicRmw(RmwOp, Value, Value),
    CmpXchg(Value, Value, Value),
    /// allocated type, array size (an i32 constant), alignment
    Alloca(Ty, Value, u32),
    Br(Block),
    CondBr(Value, Block, Block),
    Switch(Value, Block, Vec<(Value, Block)>),
    Ret,
    Unreachable,
}

#[derive(Clone)]
struct InstDef {
    op: Op,
    ty: Ty,
}

// ------------------------------------------------------------- metadata

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Md(u32);

enum MdDef {
    Str(String),
    Val(Ty, Value),
    Node(Vec<Option<Md>>),
}

// --------------------------------------------------------------- module

/// Fast-math flags (LLVM 3.7 bitcode encoding).
pub mod fmf {
    pub const NONE: u64 = 0;
    pub const UNSAFE_ALGEBRA: u64 = 1;
    pub const NO_NANS: u64 = 2;
    pub const NO_INFS: u64 = 4;
    pub const NO_SIGNED_ZEROS: u64 = 8;
    pub const ALLOW_RECIPROCAL: u64 = 16;
    /// HLSL's default (`fast`).
    pub const FAST: u64 = 31;
}

/// An unguarded flat-heap load. Only its bounds test and descriptor index
/// change if the optimizer proves that `hi` is a zero-extended bit.
pub(super) struct FlatRead {
    pub hi: Value,
    pub test: u32,
    pub slot: u32,
    pub valid1: Value,
    pub slot1: Value,
}

pub struct Module {
    pub(super) flat_reads: Vec<FlatRead>,
    types: Vec<TypeDef>,
    type_ids: HashMap<TypeDef, Ty>,
    /// Hot scalar accessors retain their IDs after the first interning lookup.
    scalar_types: [Ty; 6],
    consts: Vec<ConstDef>,
    const_ids: HashMap<ConstDef, u32>,
    /// Constant IDs for the register words -1 through 254, interned on demand.
    small_words: [u32; 256],
    funcs: Vec<FuncDecl>,
    func_ids: HashMap<String, u32>,
    /// Most recent overload of each DXIL opcode declared in this module.
    dx_ops: Vec<Option<(Box<str>, Option<&'static str>, u32)>>,
    globals: Vec<GlobalDef>,
    insts: Vec<InstDef>,
    def_block: Vec<Block>,
    blocks: Vec<Vec<u32>>,
    preserve_block_boundary: Vec<bool>,
    pub(super) has_spin_exchange: bool,
    cur: Block,
    insert_before_term: bool,
    md: Vec<MdDef>,
    named_md: Vec<(String, Vec<Md>)>,
    md_strings: HashMap<String, Md>,
    /// The first misuse of the builder (see [`Module::error`]); later ones are dropped.
    error: std::cell::RefCell<Option<String>>,
}

impl Default for Module {
    fn default() -> Self {
        Self::new()
    }
}


impl Module {
    pub fn new() -> Self {
        Module {
            types: Vec::new(),
            type_ids: HashMap::new(),
            scalar_types: [Ty(u32::MAX); 6],
            consts: Vec::new(),
            const_ids: HashMap::new(),
            small_words: [u32::MAX; 256],
            funcs: Vec::new(),
            func_ids: HashMap::new(),
            dx_ops: Vec::new(),
            globals: Vec::new(),
            insts: Vec::new(),
            def_block: Vec::new(),
            blocks: vec![Vec::new()],
            preserve_block_boundary: vec![false],
            flat_reads: Vec::new(),
            has_spin_exchange: false,
            cur: Block(0),
            insert_before_term: false,
            md: Vec::new(),
            named_md: Vec::new(),
            md_strings: HashMap::new(),
            error: std::cell::RefCell::new(None),
        }
    }

    // ---- errors

    /// Records a misuse of the builder (the first one is kept). The builder carries on with a
    /// placeholder so callers need no error paths; [`Module::try_to_bitcode`] (and the
    /// `Shader::try_finish*` methods) then fail with this message instead of emitting.
    pub fn fail(&self, msg: impl Into<String>) {
        let mut e = self.error.borrow_mut();
        if e.is_none() {
            *e = Some(msg.into());
        }
    }
    /// The first recorded builder error, if any.
    pub fn error(&self) -> Option<String> {
        self.error.borrow().clone()
    }

    // ---- types

    fn ty(&mut self, t: TypeDef) -> Ty {
        if let Some(&id) = self.type_ids.get(&t) {
            return id;
        }
        let id = Ty(self.types.len() as u32);
        self.types.push(t.clone());
        self.type_ids.insert(t, id);
        id
    }
    fn scalar_ty(&mut self, slot: usize, def: TypeDef) -> Ty {
        let cached = self.scalar_types[slot];
        if cached.0 != u32::MAX {
            return cached;
        }
        let ty = self.ty(def);
        self.scalar_types[slot] = ty;
        ty
    }
    pub fn void(&mut self) -> Ty {
        self.scalar_ty(0, TypeDef::Void)
    }
    pub fn label(&mut self) -> Ty {
        self.ty(TypeDef::Label)
    }
    pub fn metadata(&mut self) -> Ty {
        self.ty(TypeDef::Metadata)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn i1(&mut self) -> Ty {
        self.scalar_ty(1, TypeDef::Int(1))
    }
    pub fn i8(&mut self) -> Ty {
        self.scalar_ty(2, TypeDef::Int(8))
    }
    pub fn i32(&mut self) -> Ty {
        self.scalar_ty(3, TypeDef::Int(32))
    }
    pub fn i64(&mut self) -> Ty {
        self.scalar_ty(4, TypeDef::Int(64))
    }
    pub fn f16(&mut self) -> Ty {
        self.ty(TypeDef::Half)
    }
    pub fn f32(&mut self) -> Ty {
        self.scalar_ty(5, TypeDef::Float)
    }
    pub fn f64(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, pointee: Ty, addrspace: u32) -> Ty {
        self.ty(TypeDef::Ptr(pointee, addrspace))
    }
    pub fn array(&mut self, n: u64, elem: Ty) -> Ty {
        self.ty(TypeDef::Array(n, elem))
    }
    pub fn named_struct(&mut self, name: &str, elems: &[Ty]) -> Ty {
        self.ty(TypeDef::Struct(Some(name.to_string()), elems.to_vec()))
    }
    pub fn func_ty(&mut self, ret: Ty, params: &[Ty]) -> Ty {
        self.ty(TypeDef::Func(ret, params.to_vec()))
    }

    pub fn is_float(&self, t: Ty) -> bool {
        matches!(self.types[t.0 as usize], TypeDef::Half | TypeDef::Float | TypeDef::Double)
    }
    pub(super) fn float_width(&self, t: Ty) -> Option<u32> {
        match self.types[t.0 as usize] {
            TypeDef::Half => Some(16),
            TypeDef::Float => Some(32),
            TypeDef::Double => Some(64),
            _ => None,
        }
    }
    pub fn int_width(&self, t: Ty) -> Option<u32> {
        match self.types[t.0 as usize] {
            TypeDef::Int(w) => Some(w),
            _ => None,
        }
    }
    fn struct_elem(&mut self, t: Ty, i: u32) -> Ty {
        let r = match &self.types[t.0 as usize] {
            TypeDef::Struct(_, e) => e.get(i as usize).copied(),
            TypeDef::Array(_, e) => Some(*e),
            _ => None,
        };
        r.unwrap_or_else(|| {
            self.fail(format!("extractvalue {i} from {:?}", self.types[t.0 as usize]));
            self.i32()
        })
    }
    fn pointee_of(&self, t: Ty) -> Option<(Ty, u32)> {
        match self.types[t.0 as usize] {
            TypeDef::Ptr(p, a) => Some((p, a)),
            _ => None,
        }
    }
    fn pointee(&mut self, t: Ty) -> (Ty, u32) {
        self.pointee_of(t).unwrap_or_else(|| {
            self.fail(format!("not a pointer: {:?}", self.types[t.0 as usize]));
            (self.i32(), 0)
        })
    }

    // ---- constants

    fn constant(&mut self, c: ConstDef) -> Value {
        if let Some(&id) = self.const_ids.get(&c) {
            return Value::Const(id);
        }
        let id = self.consts.len() as u32;
        self.consts.push(c.clone());
        self.const_ids.insert(c, id);
        Value::Const(id)
    }
    /// An integer constant; `v` is truncated / sign-extended to the type's width.
    pub fn const_int(&mut self, ty: Ty, v: u64) -> Value {
        let w = self.int_width(ty).unwrap_or_else(|| {
            self.fail(format!("const_int of {:?}", self.types[ty.0 as usize]));
            64
        });
        let sext = if w >= 64 { v as i64 } else { ((v << (64 - w)) as i64) >> (64 - w) };
        self.constant(ConstDef::Int(ty, sext))
    }
    pub fn i32c(&mut self, v: u32) -> Value {
        let slot = v.wrapping_add(1) as usize;
        if let Some(&id) = self.small_words.get(slot) {
            if id != u32::MAX {
                return Value::Const(id);
            }
        }
        let t = self.i32();
        let value = self.const_int(t, v as u64);
        if let (Some(cell), Value::Const(id)) = (self.small_words.get_mut(slot), value) {
            *cell = id;
        }
        value
    }
    pub fn i8c(&mut self, v: u8) -> Value {
        let t = self.i8();
        self.const_int(t, v as u64)
    }
    pub fn i1c(&mut self, v: bool) -> Value {
        let t = self.i1();
        self.const_int(t, v as u64)
    }
    pub fn f32c(&mut self, bits: u32) -> Value {
        let t = self.f32();
        self.constant(ConstDef::Float(t, bits as u64))
    }
    /// A floating-point constant of a half / float / double type from raw bits.
    /// Bits above the type's width are ignored (as LLVM's reader truncates
    /// them), so equal constants intern to one value.
    pub fn const_float(&mut self, ty: Ty, bits: u64) -> Value {
        let bits = match self.types[ty.0 as usize] {
            TypeDef::Half => bits & 0xFFFF,
            TypeDef::Float => bits & 0xFFFF_FFFF,
            TypeDef::Double => bits,
            ref other => {
                self.fail(format!("const_float of {other:?}"));
                bits
            }
        };
        self.constant(ConstDef::Float(ty, bits))
    }
    pub fn undef(&mut self, ty: Ty) -> Value {
        self.constant(ConstDef::Undef(ty))
    }
    pub fn null(&mut self, ty: Ty) -> Value {
        self.constant(ConstDef::Null(ty))
    }
    pub fn aggregate(&mut self, ty: Ty, elems: &[Value]) -> Value {
        self.constant(ConstDef::Aggregate(ty, elems.to_vec()))
    }

    /// Packed `[N x i32]` constant data array (`CST_CODE_DATA`), avoiding interning each element.
    pub fn const_data_i32(&mut self, words: &[u32]) -> Value {
        let i32 = self.i32();
        let at = self.array(words.len() as u64, i32);
        if words.is_empty() {
            return self.null(at);
        }
        self.constant(ConstDef::DataI32(at, words.to_vec()))
    }

    // ---- functions and globals

    /// Declares (or finds) a function by name.
    pub fn declare(&mut self, name: &str, ty: Ty, attrs: FnAttrs) -> u32 {
        if let Some(&f) = self.func_ids.get(name) {
            if self.funcs[f as usize].ty != ty {
                self.fail(format!("function {name} redeclared with another type"));
            }
            return f;
        }
        let f = self.funcs.len() as u32;
        self.funcs.push(FuncDecl { name: name.to_string(), ty, attrs, defined: false, helper_body: None });
        self.func_ids.insert(name.to_string(), f);
        f
    }

    pub(super) fn declare_dx_op(&mut self, op: u32, name: &str, suffix: Option<&'static str>, ret: Ty, args: &[Value], attrs: FnAttrs) -> u32 {
        let slot = op as usize;
        if let Some(Some((cached_name, cached_suffix, f))) = self.dx_ops.get(slot) {
            if cached_name.as_ref() == name && *cached_suffix == suffix {
                if let TypeDef::Func(r, params) = &self.types[self.funcs[*f as usize].ty.0 as usize] {
                    // A function operand can intern a new pointer type. Let
                    // type_of handle it on the declaration path below.
                    if *r == ret && params.len() == 1 + args.len() && args.iter().zip(&params[1..]).all(|(&a, &t)| {
                        !matches!(a, Value::Func(_)) && self.value_ty(a) == t
                    }) {
                        return *f;
                    }
                }
            }
        }
        let full = match suffix {
            Some(s) => format!("dx.op.{name}.{s}"),
            None => format!("dx.op.{name}"),
        };
        let mut params = Vec::with_capacity(1 + args.len());
        params.push(self.i32());
        params.extend(args.iter().map(|&a| self.type_of(a)));
        let ty = self.func_ty(ret, &params);
        let f = self.declare(&full, ty, attrs);
        // The public builder accepts arbitrary opcode numbers. Bound the cache
        // independently of those numbers and leave larger ones on the normal path.
        if slot < 256 {
            if self.dx_ops.len() <= slot { self.dx_ops.resize_with(slot + 1, || None); }
            self.dx_ops[slot] = Some((name.into(), suffix, f));
        }
        f
    }

    /// Declares the entry point `void name()`; its body is built with the
    /// instruction methods.
    pub fn define_entry(&mut self, name: &str) -> u32 {
        let v = self.void();
        let ty = self.func_ty(v, &[]);
        let f = self.declare(name, ty, FnAttrs::None);
        if self.funcs.iter().any(|f| f.defined) {
            self.fail(format!("a second defined function ({name})"));
        }
        self.funcs[f as usize].defined = true;
        f
    }

    pub(super) fn scalar_load_function(&self, width: u32) -> Option<u32> {
        self.func_ids.get(scalar_load_name(width)).copied()
    }

    /// Move the newly lowered straight-line load into an internal function. Its
    /// leading placeholders become arguments. All output stores follow the value definitions.
    pub(super) fn finish_scalar_load_function(&mut self, caller: Block, width: u32, result: Value) -> u32 {
        self.finish_heap_load(caller, scalar_load_name(width), 5, width, result)
    }

    pub(super) fn heap_quad_function(&self) -> Option<u32> {
        self.func_ids.get(RAW_HEAP_QUAD).copied()
    }

    pub(super) fn finish_heap_load(&mut self, caller: Block, name: &str, inputs: usize, width: u32, result: Value) -> u32 {
        let args = inputs + width as usize - 1;
        let word = self.i32();
        let mut params = [word; 8];
        let attrs = if width == 1 {
            FnAttrs::ReadOnly
        } else {
            params[inputs..args].fill(self.ptr(word, 0));
            FnAttrs::NoUnwind
        };
        self.finish_word_helper(caller, name, &params[..args], attrs, result)
    }

    pub(super) fn format_function(&self, name: &str) -> Option<u32> {
        self.func_ids.get(name).copied()
    }

    pub(super) fn finish_format_function(&mut self, caller: Block, name: &str, result: Value) -> u32 {
        let word = self.i32();
        self.finish_word_helper(caller, name, &[word; 3], FnAttrs::ReadNone, result)
    }

    fn finish_word_helper(&mut self, caller: Block, name: &str, params: &[Ty], attrs: FnAttrs, result: Value) -> u32 {
        let word = self.i32();
        let args = params.len();
        let ids = self.blocks.pop().expect("helper block");
        self.preserve_block_boundary.pop();
        let base = ids[0];
        debug_assert!(ids.iter().copied().eq(base..self.insts.len() as u32));
        let mut instructions = self.insts.split_off(base as usize + args);
        self.insts.truncate(base as usize);
        self.def_block.truncate(base as usize);
        let local = |v| match v {
            Value::Inst(i) => Value::Inst(i.checked_sub(base).expect("operand from outside helper")),
            v => v,
        };
        for inst in &mut instructions {
            inst.op.map_operands(local);
        }
        self.set_block(caller);
        let ty = self.func_ty(word, params);
        let f = self.declare(name, ty, attrs);
        self.funcs[f as usize].helper_body = Some(Box::new(HelperBody {
            blocks: 1, args: args as u32, instructions, result: local(result),
        }));
        f
    }

    fn word_fmad_function(&mut self) -> u32 {
        if let Some(&f) = self.func_ids.get(FMAD_WORDS) { return f; }
        let word = self.i32();
        let float = self.f32();
        let op = self.i32c(super::ops::Tertiary::FMad as u32);
        let sig = self.func_ty(float, &[word, float, float, float]);
        let mad = self.declare("dx.op.tertiary.f32", sig, FnAttrs::ReadNone);
        let ty = self.func_ty(word, &[word, word, word]);
        let f = self.declare(FMAD_WORDS, ty, FnAttrs::ReadNone);
        let mut instructions = Vec::with_capacity(5);
        let mut emit = |ty, op| {
            let result = Value::Inst(3 + instructions.len() as u32);
            instructions.push(InstDef { op, ty });
            result
        };
        let [x, y, z] = [0, 1, 2].map(|i| emit(float, Op::Cast(CastOp::BitCast, Value::Inst(i), float)));
        let mad = emit(float, Op::Call(mad, vec![op, x, y, z]));
        let result = emit(word, Op::Cast(CastOp::BitCast, mad, word));
        self.funcs[f as usize].helper_body = Some(Box::new(HelperBody { blocks: 1, args: 3, instructions, result }));
        f
    }

    pub(super) fn word_fmad(&mut self, a: Value, b: Value, c: Value) -> Value {
        let word = self.i32();
        let float = self.f32();
        let f = self.word_fmad_function();
        let words = [a, b, c].map(|v| {
            if let Value::Inst(i) = v {
                if let Op::Cast(CastOp::BitCast, bits, _) = self.insts[i as usize].op {
                    if self.value_ty(bits) == word { return bits; }
                }
            }
            self.bitcast(v, word)
        });
        let result = self.call(f, &words);
        self.bitcast(result, float)
    }

    /// Dispatch planning sees the full operation costs. Once the pieces are fixed,
    /// outline word-to-word sites whose floating-point result has no other user.
    pub(super) fn outline_compute_fmad(&mut self) {
        // Amortize the declaration and the five-instruction body.
        const MIN_SITES: usize = 4;
        let Some(&mad) = self.func_ids.get("dx.op.tertiary.f32") else { return };
        let word = self.i32();
        let mut sites = Vec::new();
        for &id in self.blocks.iter().flatten() {
            let Op::Cast(CastOp::BitCast, Value::Inst(call), ty) = self.insts[id as usize].op else { continue };
            if ty != word { continue; }
            let Op::Call(f, args) = &self.insts[call as usize].op else { continue };
            if *f != mad { continue; }
            let &[opcode, a, b, c] = args.as_slice() else { continue };
            if self.const_u64(opcode) != Some(super::ops::Tertiary::FMad as u64) { continue; }
            let inputs = [a, b, c].map(|arg| match arg {
                Value::Inst(i) => match self.insts[i as usize].op {
                    Op::Cast(CastOp::BitCast, v, _) if self.value_ty(v) == word => Some(v),
                    _ => None,
                },
                Value::Const(i) if matches!(self.consts[i as usize], ConstDef::Float(..) | ConstDef::Null(_)) => Some(arg),
                _ => None,
            });
            if let [Some(x), Some(y), Some(z)] = inputs {
                sites.push((id, call, [a, b, c], [x, y, z]));
            }
        }
        if sites.len() < MIN_SITES { return; }
        let mut uses = vec![0usize; self.insts.len()];
        let mut count = |v| { if let Value::Inst(i) = v { uses[i as usize] += 1; } };
        for &id in self.blocks.iter().flatten() {
            self.insts[id as usize].op.for_each_operand(&mut count);
        }
        for md in &self.md {
            if let MdDef::Val(_, v) = md { count(*v); }
        }
        sites.retain(|&(_, call, _, _)| uses[call as usize] == 1);
        if sites.len() < MIN_SITES { return; }
        let helper = self.word_fmad_function();
        let mut remove = vec![false; self.insts.len()];
        for (id, call, args, words) in sites {
            let words = words.map(|v| match v {
                Value::Const(i) => match self.consts[i as usize] {
                    ConstDef::Float(_, bits) => self.i32c(bits as u32),
                    ConstDef::Null(_) => self.i32c(0),
                    _ => v,
                },
                _ => v,
            });
            self.insts[id as usize].op = Op::Call(helper, words.to_vec());
            remove[call as usize] = true;
            for arg in args {
                if let Value::Inst(i) = arg {
                    uses[i as usize] -= 1;
                    remove[i as usize] = uses[i as usize] == 0;
                }
            }
        }
        for block in &mut self.blocks { block.retain(|&i| !remove[i as usize]); }
    }

    /// Fold the low-word carry and the flat read's high-zero remapping into one call.
    pub(super) fn carried_read_window(&mut self, hi: Value, base: Value) -> Option<Value> {
        let Value::Inst(sum) = hi else { return None };
        let Op::Bin(BinOp::Add, a, b, 0) = self.insts[sum as usize].op else { return None };
        let word = self.i32();
        for (start, ext) in [(a, b), (b, a)] {
            let Value::Inst(ext) = ext else { continue };
            let Op::Cast(CastOp::ZExt, Value::Inst(carry), _) = self.insts[ext as usize].op else { continue };
            let Op::Cmp(Pred::ULt, low, prior) = self.insts[carry as usize].op else { continue };
            if self.value_ty(low) != word { continue; }
            let f = if let Some(&f) = self.func_ids.get(CARRIED_READ_WINDOW) {
                f
            } else {
                let caller = self.current_block();
                let body = self.new_block();
                self.set_block(body);
                let [low, prior, start, base] = std::array::from_fn(|_| self.phi(word));
                let carry = self.cmp(Pred::ULt, low, prior);
                let carry = self.cast(CastOp::ZExt, carry, word);
                let high = self.bin(BinOp::Add, start, carry);
                let distance = self.bin(BinOp::Sub, high, base);
                let zero = self.i32c(0);
                let is_zero = self.cmp(Pred::Eq, high, zero);
                let result = self.select(is_zero, zero, distance);
                self.finish_word_helper(caller, CARRIED_READ_WINDOW, &[word; 4], FnAttrs::ReadNone, result)
            };
            return Some(self.call(f, &[low, prior, start, base]));
        }
        None
    }

    pub(super) fn legacy_product(&mut self, a: Value, b: Value) -> Value {
        const NAME: &str = "xcl.mul.legacy";
        let word = self.i32();
        let float = self.f32();
        let f = if let Some(&f) = self.func_ids.get(NAME) {
            f
        } else {
            let bit = self.i1();
            let zero = self.f32c(0);
            let ty = self.func_ty(word, &[word, word]);
            let f = self.declare(NAME, ty, FnAttrs::ReadNone);
            let mut instructions = Vec::new();
            let mut emit = |ty, op| {
                let result = Value::Inst(2 + instructions.len() as u32);
                instructions.push(InstDef { op, ty });
                result
            };
            let x = emit(float, Op::Cast(CastOp::BitCast, Value::Inst(0), float));
            let y = emit(float, Op::Cast(CastOp::BitCast, Value::Inst(1), float));
            let x_zero = emit(bit, Op::Cmp(Pred::FOEq, x, zero));
            let y_zero = emit(bit, Op::Cmp(Pred::FOEq, y, zero));
            let either = emit(bit, Op::Bin(BinOp::Or, x_zero, y_zero, 0));
            let product = emit(float, Op::Bin(BinOp::Mul, x, y, 0));
            let selected = emit(float, Op::Select(either, zero, product));
            let result = emit(word, Op::Cast(CastOp::BitCast, selected, word));
            self.funcs[f as usize].helper_body = Some(Box::new(HelperBody { blocks: 1, args: 2, instructions, result }));
            f
        };
        let a = self.bitcast(a, word);
        let b = self.bitcast(b, word);
        let result = self.call(f, &[a, b]);
        self.bitcast(result, float)
    }

    pub(super) fn half_rne(&mut self, bits: Value) -> Value {
        const NAME: &str = "xcl.f16.rne";
        let function = if let Some(&id) = self.func_ids.get(NAME) {
            id
        } else {
            let word = self.i32();
            let float = self.f32();
            let bit = self.i1();
            let ty = self.func_ty(word, &[word]);
            let id = self.declare(NAME, ty, FnAttrs::ReadNone);
            let x = Value::Inst(0);
            let mut instructions = Vec::new();
            let mut emit = |ty, op| {
                let result = Value::Inst(1 + instructions.len() as u32);
                instructions.push(InstDef { op, ty });
                result
            };
            let ax = emit(word, Op::Bin(BinOp::And, x, self.i32c(0x7fff_ffff), 0));
            let sign = emit(word, Op::Bin(BinOp::LShr, x, self.i32c(16), 0));
            let sign = emit(word, Op::Bin(BinOp::And, sign, self.i32c(0x8000), 0));
            // Adding 0.5 rounds subnormal significands at binary16 spacing.
            let magnitude = emit(float, Op::Cast(CastOp::BitCast, ax, float));
            let biased = emit(float, Op::Bin(BinOp::Add, magnitude, self.f32c(0.5f32.to_bits()), 0));
            let biased = emit(word, Op::Cast(CastOp::BitCast, biased, word));
            let subnormal = emit(word, Op::Bin(BinOp::Add, biased, self.i32c(0u32.wrapping_sub(0x3f00_0000)), 0));
            // Add half an ulp minus one, plus the retained low bit for ties.
            let retained = emit(word, Op::Bin(BinOp::LShr, ax, self.i32c(13), 0));
            let odd = emit(word, Op::Bin(BinOp::And, retained, self.i32c(1), 0));
            let rounded = emit(word, Op::Bin(BinOp::Add, ax, self.i32c(0xc800_0fff), 0));
            let rounded = emit(word, Op::Bin(BinOp::Add, rounded, odd, 0));
            let normal = emit(word, Op::Bin(BinOp::LShr, rounded, self.i32c(13), 0));
            let small = emit(bit, Op::Cmp(Pred::ULt, ax, self.i32c(0x3880_0000)));
            let finite = emit(word, Op::Select(small, subnormal, normal));
            let nan = emit(bit, Op::Cmp(Pred::UGt, ax, self.i32c(0x7f80_0000)));
            let payload = emit(word, Op::Bin(BinOp::And, retained, self.i32c(0x01ff), 0));
            let quiet_nan = emit(word, Op::Bin(BinOp::Or, payload, self.i32c(0x7e00), 0));
            let overflow = emit(word, Op::Select(nan, quiet_nan, self.i32c(0x7c00)));
            let large = emit(bit, Op::Cmp(Pred::UGe, ax, self.i32c(0x4780_0000)));
            let magnitude = emit(word, Op::Select(large, overflow, finite));
            let result = emit(word, Op::Bin(BinOp::Or, sign, magnitude, 0));
            self.funcs[id as usize].helper_body = Some(Box::new(HelperBody { blocks: 1, args: 1, instructions, result }));
            id
        };
        self.call(function, &[bits])
    }

    /// Participating lanes fence their exchange stores, elect one lane to signal and
    /// poll the partner, all of them going round the polling loop with it, and fence
    /// before loading the peer slots.
    /// Failure stays latched in the sign bit. Otherwise a missing partner returns zero and a successful exchange returns one.
    /// `limit`: the polls before a wait gives up (`Lw::spin_log2`, the program's spin bound);
    /// such a wait returns `SPIN_TIMED_OUT` (`XCL_SPIN_STATS` counts it). `fail_fast`
    /// (`XCL_X_FAIL_FAST`): the partner's count is read before its failure mark, so a partner
    /// that met this exchange and then left (`Lw::pair_exit`) still counts as met. Both are the
    /// same for every exchange of a program: the shader has one helper.
    pub(super) fn spin_wait(&mut self, own: Value, other: Value, epoch: Value, partners: Value, prior: Value, limit: u32, fail_fast: bool) -> Value {
        let f = if let Some(&f) = self.func_ids.get(SPIN_WAIT) {
            f
        } else {
            let ptr = self.type_of(own);
            let word = self.i32();
            let bit = self.i1();
            let void = self.void();
            let pair = self.ty(TypeDef::Struct(None, vec![word, bit]));
            let ty = self.func_ty(word, &[ptr, ptr, word, word, word]);
            let f = self.declare(SPIN_WAIT, ty, FnAttrs::NoDuplicate);
            let barrier_ty = self.func_ty(void, &[word, word]);
            let fence = self.declare("dx.op.barrier", barrier_ty, FnAttrs::NoDuplicate);
            let first_ty = self.func_ty(bit, &[word]);
            let first = self.declare("dx.op.waveIsFirstLane", first_ty, FnAttrs::NoUnwind);
            let ballot_ty = self.func_ty(word, &[word, bit]);
            let count = self.declare("dx.op.waveAllOp", ballot_ty, FnAttrs::NoUnwind);
            let read_ty = self.func_ty(word, &[word, word]);
            let read = self.declare("dx.op.waveReadLaneFirst.i32", read_ty, FnAttrs::NoUnwind);
            let fence_args = vec![self.i32c(80), self.i32c(super::ops::barrier::TGSM_FENCE)];
            let first_op = self.i32c(110);
            let count_op = self.i32c(135);
            let read_op = self.i32c(118);
            let yes = self.i1c(true);
            let [own, other, epoch, partners, prior] = [0, 1, 2, 3, 4].map(Value::Inst);
            // Every participating lane runs the polling loop and takes each branch together: the
            // values that decide one are read from the first lane (`waveReadLaneFirst`), and only
            // the arrival add, the counter load and the timeout CAS are that lane's alone. A form
            // in which the other lanes skip straight to the end counts on them waiting there for
            // the polling lane before they load the peer's slots; NVIDIA's compiler does not keep
            // that once the loop is written into the caller. The loop is a plain while loop (one
            // back edge, one exit; the outcome is selected, not branched to): dxil-spirv's
            // structurizer leaves a loop with several exits and selections inside spinning.
            let [outer, participating_lanes, signal, signalled, poll, load, loaded, cas, after, exit, end] =
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(Block);
            let zero = self.i32c(0);
            let one = self.i32c(1);
            let fail = self.i32c(SPIN_FAILED);
            let limit = self.i32c(limit);
            let timeout = self.i32c(SPIN_TIMED_OUT);
            let count_mask = self.i32c(SPIN_COUNT);
            let exited = self.i32c(SPIN_EXITED);
            let high = self.i32c(SPIN_FAILED | SPIN_EXITED);
            let mut instructions = Vec::new();
            let mut next = 5;
            let mut emit = |ty, op| {
                let value = Value::Inst(next);
                if ty != void { next += 1; }
                instructions.push(InstDef { ty, op });
                value
            };
            let alive = emit(bit, Op::Cmp(Pred::SGe, prior, zero));
            let present = emit(bit, Op::Cmp(Pred::Ne, partners, zero));
            let participating = emit(bit, Op::Bin(BinOp::And, alive, present, 0));
            let skipped = emit(word, Op::Select(alive, zero, prior));
            emit(void, Op::CondBr(participating, participating_lanes, end));
            let need = emit(word, Op::Bin(BinOp::Mul, epoch, partners, 0));
            emit(void, Op::Call(fence, fence_args.clone()));
            let lanes = emit(word, Op::Call(count, vec![count_op, yes]));
            let first = emit(bit, Op::Call(first, vec![first_op]));
            emit(void, Op::CondBr(first, signal, signalled));

            // One lane signals the arrival of all.
            let added = emit(word, Op::AtomicRmw(RmwOp::Add, own, lanes));
            emit(void, Op::Br(signalled));
            let old = emit(word, Op::Phi(vec![(added, signal), (zero, participating_lanes)]));
            let old = emit(word, Op::Call(read, vec![read_op, old]));
            // Either counter reaching bits 30..31 (exited/failed/overflow) invalidates the exchange.
            let after_add = emit(word, Op::Bin(BinOp::Add, old, lanes, 0));
            let bounds = emit(word, Op::Bin(BinOp::Or, old, after_add, 0));
            let bounds = emit(word, Op::Bin(BinOp::Or, bounds, need, 0));
            let bounds = emit(word, Op::Bin(BinOp::And, bounds, high, 0));
            let bad = emit(bit, Op::Cmp(Pred::Ne, bounds, zero));
            emit(void, Op::CondBr(bad, exit, poll));

            // Each pass: one lane loads the peer's counter, all read it.
            let n = emit(word, Op::Phi(Vec::new()));
            emit(void, Op::CondBr(first, load, loaded));
            let polled = emit(word, Op::AtomicRmw(RmwOp::Add, other, zero));
            emit(void, Op::Br(loaded));
            let seen = emit(word, Op::Phi(vec![(polled, load), (zero, poll)]));
            let c = emit(word, Op::Call(read, vec![read_op, seen]));
            let failed = emit(bit, Op::Cmp(Pred::SLt, c, zero));
            // The arrived count (under COUNT_MASK) before EXITED: a partner leaving the program
            // right after its last exchange cannot spoil a rendezvous it completed.
            let arrived = emit(word, Op::Bin(BinOp::And, c, count_mask, 0));
            let done = emit(bit, Op::Cmp(Pred::UGe, arrived, need));
            let n1 = emit(word, Op::Bin(BinOp::Add, n, one, 0));
            let peer_exited_bits = emit(word, Op::Bin(BinOp::And, c, exited, 0));
            let peer_exited = emit(bit, Op::Cmp(Pred::Ne, peer_exited_bits, zero));
            let spent = emit(bit, Op::Cmp(Pred::UGe, n1, limit));
            let out = emit(bit, Op::Bin(BinOp::Or, peer_exited, spent, 0));
            // Past the budget or once the peer has exited, publish failure only if the peer has not
            // advanced (one lane's CAS).
            let settled = emit(bit, Op::Bin(BinOp::Or, failed, done, 0));
            let open = emit(bit, Op::Bin(BinOp::Xor, settled, yes, 0));
            let publish_failure = emit(bit, Op::Bin(BinOp::And, out, open, 0));
            let mark = emit(bit, Op::Bin(BinOp::And, publish_failure, first, 0));
            let failure = emit(word, Op::Bin(BinOp::Or, c, fail, 0));
            emit(void, Op::CondBr(mark, cas, after));
            let exchanged = emit(pair, Op::CmpXchg(other, c, failure));
            let swapped = emit(word, Op::Extract(exchanged, 0));
            emit(void, Op::Br(after));
            let actual = emit(word, Op::Phi(vec![(swapped, cas), (zero, loaded)]));
            let actual = emit(word, Op::Call(read, vec![read_op, actual]));
            let marked_partner = emit(bit, Op::Cmp(Pred::Eq, actual, c));
            let already_failed = emit(bit, Op::Cmp(Pred::SLt, actual, zero));
            let lost = emit(bit, Op::Bin(BinOp::Or, marked_partner, already_failed, 0));
            let actual_arrived = emit(word, Op::Bin(BinOp::And, actual, count_mask, 0));
            let raced_done = emit(bit, Op::Cmp(Pred::UGe, actual_arrived, need));
            // Fail-fast mode gives a completed exchange precedence over a peer's failure mark.
            // Build that precedence into the predicates so the loop retains a single exit.
            let (met, poll_fail, raced_met, raced_fail) = if fail_fast {
                let unfinished = emit(bit, Op::Bin(BinOp::Xor, done, yes, 0));
                let poll_fail = emit(bit, Op::Bin(BinOp::And, failed, unfinished, 0));
                let raced_unfinished = emit(bit, Op::Bin(BinOp::Xor, raced_done, yes, 0));
                let raced_fail = emit(bit, Op::Bin(BinOp::And, lost, raced_unfinished, 0));
                (done, poll_fail, raced_done, raced_fail)
            } else {
                let intact = emit(bit, Op::Bin(BinOp::Xor, failed, yes, 0));
                let met = emit(bit, Op::Bin(BinOp::And, done, intact, 0));
                let won = emit(bit, Op::Bin(BinOp::Xor, lost, yes, 0));
                let raced_met = emit(bit, Op::Bin(BinOp::And, raced_done, won, 0));
                (met, failed, raced_met, lost)
            };
            let timeout_fail = emit(bit, Op::Bin(BinOp::And, publish_failure, raced_fail, 0));
            let timeout_ok = emit(bit, Op::Bin(BinOp::And, publish_failure, raced_met, 0));
            let fails = emit(bit, Op::Bin(BinOp::Or, poll_fail, timeout_fail, 0));
            let succeeds = emit(bit, Op::Bin(BinOp::Or, met, timeout_ok, 0));
            let stop = emit(bit, Op::Bin(BinOp::Or, fails, succeeds, 0));
            let gave_up = emit(word, Op::Select(peer_exited, fail, timeout));
            let failure = emit(word, Op::Select(timeout_fail, gave_up, fail));
            let outcome = emit(word, Op::Select(succeeds, one, failure));
            emit(void, Op::CondBr(stop, exit, poll));

            let result = emit(word, Op::Phi(vec![(fail, signalled), (outcome, after)]));
            emit(void, Op::Call(fence, fence_args));
            emit(void, Op::Br(end));
            let result = emit(word, Op::Phi(vec![(skipped, outer), (result, exit)]));
            // Close the polling phi now that its back edge has an SSA number.
            let poll_count = instructions.iter_mut().find(|i| matches!(&i.op, Op::Phi(v) if v.is_empty())).unwrap();
            poll_count.op = Op::Phi(vec![(zero, signalled), (n1, after)]);
            self.funcs[f as usize].helper_body = Some(Box::new(HelperBody { args: 5, blocks: 11, instructions, result }));
            f
        };
        self.call(f, &[own, other, epoch, partners, prior])
    }

    /// Signal one hardware wave's arrival and wait for its barrier generation to advance.
    /// Returns 0 only when this wave forces release after `limit` polls, otherwise 1.
    /// The poll bound (`Lw::spin_log2`) is the same for every barrier of a program.
    pub(super) fn barrier_arrive(&mut self, alive: Value, state: Value, limit: u32) -> Value {
        if let Some(&f) = self.func_ids.get(BARRIER_ARRIVE) { return self.call(f, &[alive, state]); }
        let word = self.i32();
        let ptr = self.ptr(word, 3);
        let bit = self.i1();
        let void = self.void();
        let pair = self.ty(TypeDef::Struct(None, vec![word, bit]));
        let ty = self.func_ty(word, &[ptr, ptr]);
        let f = self.declare(BARRIER_ARRIVE, ty, FnAttrs::NoDuplicate);
        let [zero, one, shift, arrived_mask, generation_step, limit, neg1] =
            [0, 1, 12, 0xfff, 0x1000, limit, u32::MAX].map(|v| self.i32c(v));
        let [entry, poll, check, release, retry, force_release, force_cas, timed_out, done] =
            [0, 1, 2, 3, 4, 5, 6, 7, 8].map(Block);
        let mut instructions = Vec::new();
        let mut next = 2;
        let mut emit = |ty, op| {
            let value = Value::Inst(next);
            if ty != void { next += 1; }
            instructions.push(InstDef { ty, op });
            value
        };
        let alive_ptr = Value::Inst(0);
        let state_ptr = Value::Inst(1);
        let old = emit(word, Op::AtomicRmw(RmwOp::Add, state_ptr, one));
        let gen = emit(word, Op::Bin(BinOp::LShr, old, shift, 0));
        let base = emit(word, Op::Bin(BinOp::Shl, gen, shift, 0));
        let new_state = emit(word, Op::Bin(BinOp::Add, base, generation_step, 0));
        emit(void, Op::Br(poll));

        let n = emit(word, Op::Phi(Vec::new()));
        let state_now = emit(word, Op::AtomicRmw(RmwOp::Add, state_ptr, zero));
        let now_gen = emit(word, Op::Bin(BinOp::LShr, state_now, shift, 0));
        let advanced = emit(bit, Op::Cmp(Pred::Ne, now_gen, gen));
        emit(void, Op::CondBr(advanced, done, check));

        let remaining = emit(word, Op::AtomicRmw(RmwOp::Add, alive_ptr, zero));
        let none = emit(bit, Op::Cmp(Pred::SLe, remaining, zero));
        let arrived = emit(word, Op::Bin(BinOp::And, state_now, arrived_mask, 0));
        let ready = emit(bit, Op::Cmp(Pred::UGe, arrived, remaining));
        let release_now = emit(bit, Op::Bin(BinOp::Or, none, ready, 0));
        emit(void, Op::CondBr(release_now, release, retry));

        let cas = emit(pair, Op::CmpXchg(state_ptr, state_now, new_state));
        let actual = emit(word, Op::Extract(cas, 0));
        let won = emit(bit, Op::Cmp(Pred::Eq, actual, state_now));
        emit(void, Op::CondBr(won, done, retry));

        let exhausted = emit(bit, Op::Cmp(Pred::UGe, n, limit));
        let n1 = emit(word, Op::Bin(BinOp::Add, n, one, 0));
        emit(void, Op::CondBr(exhausted, force_release, poll));

        // Keep the timeout's forced release. Advance its generation before removing the
        // wave from the live count so a poll cannot count a retired wave as an arrival.
        // A lost CAS either observes another release or consumes another arrival from
        // this generation, which has at most one arrival per hardware wave.
        let t_state = emit(word, Op::Phi(Vec::new()));
        let t_gen = emit(word, Op::Bin(BinOp::LShr, t_state, shift, 0));
        let t_advanced = emit(bit, Op::Cmp(Pred::Ne, t_gen, gen));
        emit(void, Op::CondBr(t_advanced, done, force_cas));

        let t_cas = emit(pair, Op::CmpXchg(state_ptr, t_state, new_state));
        let t_actual = emit(word, Op::Extract(t_cas, 0));
        let t_won = emit(bit, Op::Cmp(Pred::Eq, t_actual, t_state));
        emit(void, Op::CondBr(t_won, timed_out, force_release));

        emit(word, Op::AtomicRmw(RmwOp::Add, alive_ptr, neg1));
        emit(void, Op::Br(done));

        let result = emit(word, Op::Phi(vec![(one, poll), (one, release), (one, force_release), (zero, timed_out)]));
        let mut empty_phis = instructions.iter_mut().filter(|i| matches!(&i.op, Op::Phi(v) if v.is_empty()));
        empty_phis.next().unwrap().op = Op::Phi(vec![(zero, entry), (n1, retry)]);
        empty_phis.next().unwrap().op = Op::Phi(vec![(state_now, retry), (t_actual, force_cas)]);
        self.funcs[f as usize].helper_body = Some(Box::new(HelperBody { args: 2, blocks: 9, instructions, result }));
        self.call(f, &[alive, state])
    }

    /// Copies the synchronization helpers into their callers. vkd3d-proton's dxil-spirv
    /// cannot lower their group-shared pointer arguments. Value-only outlined helpers remain
    /// available to reduce repeated shader code.
    /// Runs on the finished module, after optimisation and dispatch-chain planning, which count
    /// on a rendezvous being one indivisible call.
    pub(super) fn inline_helpers(&mut self) {
        // One pass over the blocks: a call cuts its block, and the rest of it (the new tail block,
        // appended) is scanned when the pass reaches it. The calls' results are replaced at the
        // end, in one walk (a later call may take an earlier one's result as an argument).
        let targets = [SPIN_WAIT, BARRIER_ARRIVE].map(|name| {
            self.func_ids.get(name).copied().filter(|&id| self.funcs[id as usize].helper_body.is_some())
        });
        if targets == [None, None] {
            return;
        }
        let mut results = HashMap::new();
        let mut b = 0;
        while b < self.blocks.len() {
            let site = self.blocks[b].iter().position(|&i| matches!(&self.insts[i as usize].op,
                Op::Call(f, _) if targets.contains(&Some(*f))));
            if let Some(k) = site {
                let (call, result) = self.inline_call(b, k);
                results.insert(Value::Inst(call), result);
            }
            b += 1;
        }
        self.replace_uses(&results);
        for id in targets.into_iter().flatten() {
            self.funcs[id as usize].helper_body = None;
        }
    }

    /// Inlines the helper call at `self.blocks[b][k]`: the block is cut there, the helper's
    /// blocks follow it, and the rest of the block goes on after the helper's last block.
    /// Returns the call and the value that replaces its result.
    fn inline_call(&mut self, b: usize, k: usize) -> (u32, Value) {
        let call = self.blocks[b][k];
        let Op::Call(f, args) = self.insts[call as usize].op.clone() else { unreachable!() };
        let body = (**self.funcs[f as usize].helper_body.as_ref().unwrap()).clone();
        let base = self.blocks.len() as u32;
        let tail = Block(base + body.blocks as u32);
        for _ in 0..=body.blocks {
            self.new_block();
        }
        // the helper's numbering (arguments, then non-void instructions in order) -> values here
        let mut local: Vec<Value> = args.clone();
        let first = self.insts.len() as u32;
        for (n, inst) in body.instructions.iter().enumerate() {
            if !self.is_void(inst.ty) {
                local.push(Value::Inst(first + n as u32));
            }
        }
        let map = |v: Value| match v {
            Value::Inst(i) => local[i as usize],
            v => v,
        };
        let block = |t: Block| Block(base + t.0);
        let mut cur = base;
        for inst in &body.instructions {
            let mut op = inst.op.clone();
            op.map_operands(map);
            match &mut op {
                Op::Br(t) => *t = block(*t),
                Op::CondBr(_, t, e) => {
                    *t = block(*t);
                    *e = block(*e);
                }
                Op::Switch(_, d, cases) => {
                    *d = block(*d);
                    cases.iter_mut().for_each(|c| c.1 = block(c.1));
                }
                Op::Phi(inc) => inc.iter_mut().for_each(|p| p.1 = block(p.1)),
                _ => {}
            }
            let terminates = matches!(op, Op::Br(_) | Op::CondBr(..) | Op::Switch(..) | Op::Ret | Op::Unreachable);
            let id = self.insts.len() as u32;
            self.insts.push(InstDef { op, ty: inst.ty });
            self.def_block.push(Block(cur));
            self.blocks[cur as usize].push(id);
            if terminates {
                cur += 1;
            }
        }
        // the helper's last block returns its result: here it goes on in `tail`
        debug_assert_eq!(cur, base + body.blocks as u32 - 1);
        let id = self.insts.len() as u32;
        let void = self.void();
        self.insts.push(InstDef { op: Op::Br(tail), ty: void });
        self.def_block.push(Block(cur));
        self.blocks[cur as usize].push(id);

        // the rest of the cut block, with its terminator, moves to `tail`
        let rest = self.blocks[b].split_off(k + 1);
        self.blocks[b].pop();
        for &i in &rest {
            self.def_block[i as usize] = tail;
        }
        self.blocks[tail.0 as usize] = rest;
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op: Op::Br(Block(base)), ty: void });
        self.def_block.push(Block(b as u32));
        self.blocks[b].push(id);
        // phis of the old block's successors now come from `tail`
        let mut successors = Vec::new();
        self.successors_in(tail.0 as usize, &mut successors);
        for s in successors {
            for &i in &self.blocks[s.0 as usize] {
                let Op::Phi(inc) = &mut self.insts[i as usize].op else { break };
                inc.iter_mut().filter(|p| p.1 == Block(b as u32)).for_each(|p| p.1 = tail);
            }
        }
        (call, map(body.result))
    }

    pub fn func_value(&self, f: u32) -> Value {
        Value::Func(f)
    }

    /// A global variable (e.g. thread-group shared memory in address space 3).
    pub fn global(&mut self, name: &str, ty: Ty, addrspace: u32, init: Option<Value>, constant: bool, align: u32) -> Value {
        let ptr = self.ptr(ty, addrspace);
        let id = self.globals.len() as u32;
        self.globals.push(GlobalDef { name: name.to_string(), ty, ptr, addrspace, init, constant, align });
        Value::Global(id)
    }

    pub fn type_of(&mut self, v: Value) -> Ty {
        match v {
            Value::Global(g) => self.globals[g as usize].ptr,
            Value::Func(f) => {
                let t = self.funcs[f as usize].ty;
                self.ptr(t, 0)
            }
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Int(t, _)
                | ConstDef::Float(t, _)
                | ConstDef::Undef(t)
                | ConstDef::Null(t)
                | ConstDef::Aggregate(t, _)
                | ConstDef::DataI32(t, _) => *t,
            },
            Value::Inst(i) => self.insts[i as usize].ty,
        }
    }

    // ---- blocks

    pub fn new_block(&mut self) -> Block {
        self.blocks.push(Vec::new());
        self.preserve_block_boundary.push(false);
        Block(self.blocks.len() as u32 - 1)
    }
    /// Prevents CFG simplification from merging this block into its predecessor.
    pub fn preserve_block_boundary(&mut self, b: Block) {
        self.preserve_block_boundary[b.0 as usize] = true;
    }
    pub fn entry_block(&self) -> Block {
        Block(0)
    }
    pub fn set_block(&mut self, b: Block) {
        self.cur = b;
    }
    pub fn current_block(&self) -> Block {
        self.cur
    }
    /// Block where `v` is defined (entry block for constants, globals and functions).
    pub fn def_block(&self, v: Value) -> Option<Block> {
        match v {
            Value::Inst(i) => {
                let b = self.def_block[i as usize];
                (b.0 < self.blocks.len() as u32).then_some(b)
            }
            _ => Some(Block(0)),
        }
    }
    /// When enabled, emitting into an already-terminated block inserts immediately
    /// before its terminator (used for hoisting pure computations to a value's
    /// defining block). Returns the previous setting.
    pub fn set_insert_before_term(&mut self, on: bool) -> bool {
        let prev = self.insert_before_term;
        self.insert_before_term = on;
        prev
    }
    /// Whether the current block already ends in a terminator.
    pub fn terminated(&self) -> bool {
        self.blocks[self.cur.0 as usize].last().is_some_and(|&i| {
            matches!(self.insts[i as usize].op, Op::Br(_) | Op::CondBr(..) | Op::Switch(..) | Op::Ret | Op::Unreachable)
        })
    }

    fn push(&mut self, op: Op, ty: Ty) -> Value {
        let terminated = self.terminated();
        if terminated && !self.insert_before_term {
            self.fail(format!("instruction after a terminator in block {:?}", self.cur));
        }
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op, ty });
        self.def_block.push(self.cur);
        let list = &mut self.blocks[self.cur.0 as usize];
        if terminated && self.insert_before_term {
            let at = list.len() - 1;
            list.insert(at, id);
        } else {
            list.push(id);
        }
        Value::Inst(id)
    }

    // ---- instructions

    pub fn bin(&mut self, op: BinOp, a: Value, b: Value) -> Value {
        let t = self.type_of(a);
        debug_assert_eq!(t, self.type_of(b), "binop operand types differ");
        self.push(Op::Bin(op, a, b, 0), t)
    }
    /// Floating-point binop (`Add` = fadd, `Sub` = fsub, `Mul` = fmul,
    /// `SDiv` = fdiv, `SRem` = frem — the bitcode reader rejects `UDiv` /
    /// `URem` on floats) with fast-math flags.
    pub fn fbin(&mut self, op: BinOp, a: Value, b: Value, flags: u64) -> Value {
        let t = self.type_of(a);
        debug_assert!(self.is_float(t));
        self.push(Op::Bin(op, a, b, flags), t)
    }
    /// Integer binop with `nuw` (1) / `nsw` (2) / `exact` (1) flags.
    pub fn bin_flags(&mut self, op: BinOp, a: Value, b: Value, flags: u64) -> Value {
        let t = self.type_of(a);
        self.push(Op::Bin(op, a, b, flags), t)
    }
    pub fn cast(&mut self, op: CastOp, v: Value, to: Ty) -> Value {
        let v = if op == CastOp::SExt
            && self.int_width(to) == Some(64)
            && self.type_ids.get(&TypeDef::Int(1)).copied().is_some_and(|i1| self.type_of(v) == i1)
        {
            // Direct i1 -> i64 sign extension loses the high word on the RX 6800M.
            let i32 = self.i32();
            self.push(Op::Cast(CastOp::SExt, v, i32), i32)
        } else {
            v
        };
        self.push(Op::Cast(op, v, to), to)
    }
    fn zero_extended_bit(&self, v: Value) -> Option<Value> {
        let Value::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Cast(CastOp::ZExt, bit, _) if self.int_width(self.value_ty(bit)) == Some(1) => Some(bit),
            _ => None,
        }
    }

    pub fn bitcast(&mut self, v: Value, to: Ty) -> Value {
        if self.type_of(v) == to {
            return v;
        }
        self.cast(CastOp::BitCast, v, to)
    }
    pub fn cmp(&mut self, p: Pred, a: Value, b: Value) -> Value {
        let t = self.i1();
        self.push(Op::Cmp(p, a, b), t)
    }
    pub fn select(&mut self, c: Value, t: Value, f: Value) -> Value {
        let ty = self.type_of(t);
        self.push(Op::Select(c, t, f), ty)
    }
    pub fn extract(&mut self, agg: Value, idx: u32) -> Value {
        let at = self.type_of(agg);
        let t = self.struct_elem(at, idx);
        self.push(Op::Extract(agg, idx), t)
    }
    pub fn call(&mut self, f: u32, args: &[Value]) -> Value {
        let ret = match &self.types[self.funcs[f as usize].ty.0 as usize] {
            TypeDef::Func(r, p) => {
                let r = *r;
                if p.len() != args.len() {
                    self.fail(format!("call to {} with {} arguments", self.funcs[f as usize].name, args.len()));
                }
                r
            }
            _ => {
                self.fail(format!("call to {}, not a function type", self.funcs[f as usize].name));
                self.void()
            }
        };
        self.push(Op::Call(f, args.to_vec()), ret)
    }
    /// A phi of type `ty`; incoming edges are added with [`Module::add_incoming`].
    pub fn phi(&mut self, ty: Ty) -> Value {
        // Phis must lead their block.
        debug_assert!(self.blocks[self.cur.0 as usize].iter().all(|&i| matches!(self.insts[i as usize].op, Op::Phi(_))));
        self.push(Op::Phi(Vec::new()), ty)
    }
    /// A phi of type `ty` placed after the existing phis of block `b`, whatever
    /// the current block is and whether `b` already holds other instructions
    /// (on-the-fly SSA construction creates phis in blocks already filled).
    pub fn phi_at(&mut self, b: Block, ty: Ty) -> Value {
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op: Op::Phi(Vec::new()), ty });
        self.def_block.push(b);
        let list = &mut self.blocks[b.0 as usize];
        let at = list.iter().position(|&i| !matches!(self.insts[i as usize].op, Op::Phi(_))).unwrap_or(list.len());
        list.insert(at, id);
        Value::Inst(id)
    }
    /// A phi of type `ty` not yet in any block (place it with [`Module::place_phi`];
    /// one never placed is simply not written).
    pub fn detached_phi(&mut self, ty: Ty) -> Value {
        let id = self.insts.len() as u32;
        self.insts.push(InstDef { op: Op::Phi(Vec::new()), ty });
        self.def_block.push(Block(u32::MAX));
        Value::Inst(id)
    }
    /// Puts a [`Module::detached_phi`] after the existing phis of block `b`.
    pub fn place_phi(&mut self, b: Block, phi: Value) {
        let Value::Inst(id) = phi else { panic!("not a phi") };
        self.def_block[id as usize] = b;
        let list = &mut self.blocks[b.0 as usize];
        let at = list.iter().position(|&i| !matches!(self.insts[i as usize].op, Op::Phi(_))).unwrap_or(list.len());
        list.insert(at, id);
    }
    /// Number of incoming edges a phi has so far.
    pub fn phi_incoming(&self, phi: Value) -> Vec<(Value, Block)> {
        let Value::Inst(i) = phi else { return Vec::new() };
        match &self.insts[i as usize].op {
            Op::Phi(list) => list.clone(),
            _ => Vec::new(),
        }
    }
    pub fn add_incoming(&mut self, phi: Value, v: Value, from: Block) {
        if let Value::Inst(i) = phi {
            if let Op::Phi(list) = &mut self.insts[i as usize].op {
                list.push((v, from));
                return;
            }
        }
        self.fail(format!("add_incoming to a non-phi {phi:?}"));
    }
    pub fn load(&mut self, ptr: Value, align: u32) -> Value {
        let pt = self.type_of(ptr);
        let (t, _) = self.pointee(pt);
        self.push(Op::Load(ptr, align), t)
    }
    pub(super) fn scalar_call_output(&mut self, ptr: Value, call: Value) -> Value {
        let word = self.i32();
        self.push(Op::CallOutput { ptr, call }, word)
    }
    pub fn store(&mut self, ptr: Value, v: Value, align: u32) {
        let t = self.void();
        self.push(Op::Store(ptr, v, align), t);
    }
    /// `getelementptr inbounds` with constant / variable indices.
    pub fn gep(&mut self, ptr: Value, idx: &[Value]) -> Value {
        let pt = self.type_of(ptr);
        let (mut t, space) = self.pointee(pt);
        for _ in 1..idx.len() {
            t = match &self.types[t.0 as usize] {
                TypeDef::Array(_, e) => *e,
                other => {
                    self.fail(format!("gep into {other:?}"));
                    break;
                }
            };
        }
        let rt = self.ptr(t, space);
        self.push(Op::Gep(ptr, idx.to_vec()), rt)
    }
    pub fn atomic_rmw(&mut self, op: RmwOp, ptr: Value, v: Value) -> Value {
        let t = self.type_of(v);
        self.push(Op::AtomicRmw(op, ptr, v), t)
    }
    /// `cmpxchg` returning the old value (`{ T, i1 }` extracted at index 0).
    pub fn cmpxchg(&mut self, ptr: Value, cmp: Value, new: Value) -> Value {
        let t = self.type_of(cmp);
        let b = self.i1();
        let st = self.ty(TypeDef::Struct(None, vec![t, b]));
        let pair = self.push(Op::CmpXchg(ptr, cmp, new), st);
        self.extract(pair, 0)
    }
    /// `alloca <ty>, align <align>` (a function-local variable, e.g. an indexable array;
    /// emit it in the entry block).
    pub fn alloca(&mut self, ty: Ty, align: u32) -> Value {
        let one = self.i32c(1);
        let p = self.ptr(ty, 0);
        self.push(Op::Alloca(ty, one, align), p)
    }
    pub fn br(&mut self, to: Block) {
        let t = self.void();
        self.push(Op::Br(to), t);
    }
    pub fn cond_br(&mut self, c: Value, t: Block, f: Block) {
        let v = self.void();
        self.push(Op::CondBr(c, t, f), v);
    }
    pub fn switch(&mut self, v: Value, default: Block, cases: &[(Value, Block)]) {
        let t = self.void();
        self.push(Op::Switch(v, default, cases.to_vec()), t);
    }
    pub fn ret(&mut self) {
        let t = self.void();
        self.push(Op::Ret, t);
    }
    pub fn unreachable(&mut self) {
        let t = self.void();
        self.push(Op::Unreachable, t);
    }

    // ---- metadata

    pub fn md_str(&mut self, s: &str) -> Md {
        if let Some(&m) = self.md_strings.get(s) {
            return m;
        }
        let m = Md(self.md.len() as u32);
        self.md.push(MdDef::Str(s.to_string()));
        self.md_strings.insert(s.to_string(), m);
        m
    }
    pub fn md_value(&mut self, v: Value) -> Md {
        let t = self.type_of(v);
        let m = Md(self.md.len() as u32);
        self.md.push(MdDef::Val(t, v));
        m
    }
    pub fn md_i32(&mut self, v: u32) -> Md {
        let c = self.i32c(v);
        self.md_value(c)
    }
    pub fn md_i64(&mut self, v: u64) -> Md {
        let t = self.i64();
        let c = self.const_int(t, v);
        self.md_value(c)
    }
    pub fn md_i1(&mut self, v: bool) -> Md {
        let c = self.i1c(v);
        self.md_value(c)
    }
    pub fn md_node(&mut self, elems: &[Option<Md>]) -> Md {
        let m = Md(self.md.len() as u32);
        self.md.push(MdDef::Node(elems.to_vec()));
        m
    }
    pub fn named_md(&mut self, name: &str, nodes: &[Md]) {
        self.named_md.push((name.to_string(), nodes.to_vec()));
    }

    // ---------------------------------------------------- serialisation

    /// [`Module::to_bitcode`], or the first builder error (recorded while building or
    /// found while writing, e.g. a forward reference outside a phi).
    pub fn try_to_bitcode(&mut self, triple: &str, datalayout: &str) -> Result<Vec<u8>, String> {
        if let Some(e) = self.error() {
            return Err(e);
        }
        self.inline_helpers();
        let b = self.write_bitcode(triple, datalayout);
        match self.error() {
            Some(e) => Err(e),
            None => Ok(b),
        }
    }

    /// The module as LLVM 3.7 bitcode (`BC\xC0\xDE` …). Panics on a builder error
    /// (recorded or found while writing); [`Module::try_to_bitcode`] reports it instead.
    pub fn to_bitcode(&mut self, triple: &str, datalayout: &str) -> Vec<u8> {
        self.try_to_bitcode(triple, datalayout).unwrap_or_else(|e| panic!("DXIL builder: {e}"))
    }

    /// Static resource ranges referenced by reachable `createHandleFromBinding`
    /// calls. A dynamic binding descriptor makes the result unknowable.
    pub(super) fn referenced_bindings(&self) -> Option<Vec<(u8, u32, u32, u32)>> {
        let (order, _) = self.block_layout();
        let mut refs = Vec::new();
        for &block in &order {
            for &inst in &self.blocks[block] {
                let Op::Call(func, args) = &self.insts[inst as usize].op else { continue };
                if self.funcs[*func as usize].name != "dx.op.createHandleFromBinding" {
                    continue;
                }
                let Some(&Value::Const(bind)) = args.get(1) else { return None };
                let ConstDef::Aggregate(_, fields) = &self.consts[bind as usize] else { return None };
                let [lower, upper, space, class] = fields.as_slice() else { return None };
                refs.push((
                    self.const_u64(*class)? as u8,
                    self.const_u64(*space)? as u32,
                    self.const_u64(*lower)? as u32,
                    self.const_u64(*upper)? as u32,
                ));
            }
        }
        Some(refs)
    }

    fn write_bitcode(&mut self, triple: &str, datalayout: &str) -> Vec<u8> {
        // Blocks are written in reverse post-order of the entry's CFG (entry
        // first), so a lowering may create blocks in any order; unreachable blocks
        // are dropped. Value numbering follows that order.
        let (order, pos) = self.block_layout();

        // Global variables, declarations, and module constants nothing references
        // are left out: the validator rejects unused internal declarations, and
        // pruning dead constants keeps BLOCK_CONSTANTS compact after `optimize`.
        let (gused, fused, cused) = self.live_values(&order, &pos);
        let (tmap, live_tys) = self.live_types(&order, &gused, &fused, &cused);
        let tmap = &tmap;
        let ty_id = |t: Ty| -> u64 { tmap[t.0 as usize].expect("use of a dropped type") };

        let mut gmap: Vec<Option<u64>> = vec![None; self.globals.len()];
        let mut n_globals = 0u64;
        for (g, used) in gused.iter().enumerate() {
            if *used {
                gmap[g] = Some(n_globals);
                n_globals += 1;
            }
        }
        let gmap = &gmap;
        let mut fmap: Vec<Option<u64>> = vec![None; self.funcs.len()];
        let mut n_funcs = 0u64;
        for (f, used) in fused.iter().enumerate() {
            if *used {
                fmap[f] = Some(n_funcs);
                n_funcs += 1;
            }
        }
        let fmap = &fmap;

        // Group live constants by (nesting depth, remapped type) so SETTYPE is
        // emitted once per type while aggregate elements always precede parents.
        let mut cdepth = vec![0u32; self.consts.len()];
        let mut const_order = Vec::new();
        for (c, &used) in cused.iter().enumerate() {
            if !used {
                continue;
            }
            if let ConstDef::Aggregate(_, elems) = &self.consts[c] {
                let d = elems
                    .iter()
                    .filter_map(|&v| match v {
                        Value::Const(e) => Some(cdepth[e as usize]),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0);
                cdepth[c] = d + 1;
            }
            const_order.push(c);
        }
        const_order.sort_by_key(|&c| (cdepth[c], ty_id(self.const_ty(c))));
        let mut cmap: Vec<Option<u64>> = vec![None; self.consts.len()];
        for (k, &c) in const_order.iter().enumerate() {
            cmap[c] = Some(k as u64);
        }
        let n_consts = const_order.len() as u64;
        let cmap = &cmap;
        let const_base = n_globals + n_funcs;
        let inst_base = const_base + n_consts;

        // Absolute value ids of instruction results.
        let mut inst_ids: Vec<Option<u64>> = vec![None; self.insts.len()];
        let mut max_inst_id = inst_base;
        {
            let mut next = inst_base;
            for &b in &order {
                for &i in &self.blocks[b] {
                    if !self.is_void(self.insts[i as usize].ty) {
                        inst_ids[i as usize] = Some(next);
                        next += 1;
                    }
                }
            }
            max_inst_id = max_inst_id.max(next);
        }
        let mut max_blocks = order.len();
        for (f, &used) in self.funcs.iter().zip(&fused) {
            if let (true, Some(body)) = (used, &f.helper_body) {
                max_blocks = max_blocks.max(body.blocks);
                max_inst_id = max_inst_id.max(inst_base + u64::from(body.args) + body.instructions.len() as u64);
            }
        }
        let abs = |v: Value| -> u64 {
            match v {
                Value::Global(g) => gmap[g as usize].expect("use of a dropped global"),
                Value::Func(f) => n_globals + fmap[f as usize].expect("use of a dropped function"),
                Value::Const(c) => const_base + cmap[c as usize].expect("use of a dropped constant"),
                Value::Inst(i) => inst_ids[i as usize].unwrap_or_else(|| {
                    self.fail(format!("use of a void instruction %{i}"));
                    0
                }),
            }
        };

        let mut w = BitWriter::new();
        for b in [b'B', b'C', 0xC0, 0xDE] {
            w.emit(b as u64, 8);
        }
        w.enter_block(BLOCK_MODULE);
        w.record(MODULE_CODE_VERSION, &[1]);

        // Attribute groups: 1 = nounwind readnone, 2 = nounwind readonly,
        // 3 = nounwind, 4 = noduplicate nounwind.
        w.enter_block(BLOCK_PARAMATTR_GROUP);
        const FN: u64 = 0xFFFF_FFFF;
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[1, FN, 0, ATTR_NOUNWIND, 0, ATTR_READNONE]);
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[2, FN, 0, ATTR_NOUNWIND, 0, ATTR_READONLY]);
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[3, FN, 0, ATTR_NOUNWIND]);
        w.record(PARAMATTR_GRP_CODE_ENTRY, &[4, FN, 0, ATTR_NODUPLICATE, 0, ATTR_NOUNWIND]);
        w.end_block();
        w.enter_block(BLOCK_PARAMATTR);
        for g in 1..=4 {
            w.record(PARAMATTR_CODE_ENTRY, &[g]);
        }
        w.end_block();

        let ty_w = bit_width(live_tys.len());
        self.write_types(&mut w, &live_tys, tmap, ty_w);
        let mut operands = Vec::new();
        const STR_REC: &[AbbrevOp] = &[AbbrevOp::Fixed(2), AbbrevOp::ArrayFixed(8)];
        let str_rec = w.define_abbrev(STR_REC);
        for (code, s) in [(MODULE_CODE_TRIPLE, triple), (MODULE_CODE_DATALAYOUT, datalayout)] {
            operands.clear();
            operands.push(code as u64);
            operands.extend(s.bytes().map(u64::from));
            w.emit_abbrev(str_rec, STR_REC, &operands);
        }

        const Z: AbbrevOp = AbbrevOp::Literal(0);
        if n_globals > 0 {
            let global_ab = [
                AbbrevOp::Literal(MODULE_CODE_GLOBALVAR as u64),
                AbbrevOp::Fixed(ty_w),
                AbbrevOp::Vbr(5),
                AbbrevOp::Vbr(8),
                AbbrevOp::Fixed(2),
                AbbrevOp::Vbr(4),
                Z, Z, Z, Z, Z, Z, Z,
            ];
            let ab = w.define_abbrev(&global_ab);
            for g in self.globals.iter().enumerate().filter(|(i, _)| gused[*i]).map(|x| x.1) {
                // [valty, addrspace<<2 | explicit_type<<1 | isconst, initid+1, linkage, align, section,
                //  visibility, tls, unnamed_addr, externally_initialized, dllstorage, comdat]
                let init = g.init.map_or(0, |v| abs(v) + 1);
                let linkage = if g.init.is_some() { LINKAGE_INTERNAL } else { LINKAGE_EXTERNAL };
                let align = if g.align == 0 { 0 } else { g.align.trailing_zeros() as u64 + 1 };
                w.emit_abbrev(ab, &global_ab, &[ty_id(g.ty), ((g.addrspace as u64) << 2) | 2 | g.constant as u64, init, linkage, align]);
            }
        }
        // Only the type, prototype flag, linkage and parameter attributes vary.
        let function_ab = [
            AbbrevOp::Literal(MODULE_CODE_FUNCTION as u64), AbbrevOp::Fixed(ty_w), Z,
            AbbrevOp::Fixed(1), AbbrevOp::Fixed(2), AbbrevOp::Fixed(3),
            Z, Z, Z, Z, Z, Z, Z, Z, Z, Z,
        ];
        let function = w.define_abbrev(&function_ab);
        for f in self.funcs.iter().enumerate().filter(|(i, _)| fused[*i]).map(|x| x.1) {
            // [type, cc, isproto, linkage, paramattr, align, section, visibility,
            //  gc, unnamed_addr, prologue, dllstorage, comdat, prefix, personality]
            let proto = !f.defined && f.helper_body.is_none();
            let linkage = if f.helper_body.is_some() { LINKAGE_INTERNAL } else { LINKAGE_EXTERNAL };
            w.emit_abbrev(function, &function_ab, &[ty_id(f.ty), proto as u64, linkage, f.attrs.index()]);
        }

        // Module-level constants.
        if n_consts > 0 {
            let has_int = const_order.iter().any(|&ci| matches!(self.consts[ci], ConstDef::Int(..)));
            let has_f32 = const_order.iter().any(|&ci| matches!(self.consts[ci], ConstDef::Float(_, bits) if bits <= u32::MAX as u64));
            let has_agg = const_order.iter().any(|&ci| matches!(self.consts[ci], ConstDef::Aggregate(..)));
            let has_data = const_order.iter().any(|&ci| matches!(self.consts[ci], ConstDef::DataI32(..)));
            let val_w = bit_width_u64(inst_base.saturating_sub(1));
            const ABBREV_CST_INT: &[AbbrevOp] = &[AbbrevOp::Literal(CST_CODE_INTEGER as u64), AbbrevOp::Vbr(6)];
            const ABBREV_CST_F32: &[AbbrevOp] = &[AbbrevOp::Literal(CST_CODE_FLOAT as u64), AbbrevOp::Fixed(32)];
            const ABBREV_CST_DATA: &[AbbrevOp] = &[AbbrevOp::Literal(CST_CODE_DATA as u64), AbbrevOp::ArrayFixed(32)];
            let abbrev_cst_agg = [AbbrevOp::Literal(CST_CODE_AGGREGATE as u64), AbbrevOp::ArrayFixed(val_w)];
            let abbrev_cst_settype = [AbbrevOp::Literal(CST_CODE_SETTYPE as u64), AbbrevOp::Fixed(ty_w)];
            w.enter_block(BLOCK_CONSTANTS);
            let mut used_slots = 0u32;
            let ab_int = has_int.then(|| { used_slots += 1; w.define_abbrev(ABBREV_CST_INT) });
            let ab_f32 = has_f32.then(|| { used_slots += 1; w.define_abbrev(ABBREV_CST_F32) });
            let ab_agg = has_agg.then(|| { used_slots += 1; w.define_abbrev(&abbrev_cst_agg) });
            let ab_data = has_data.then(|| { used_slots += 1; w.define_abbrev(ABBREV_CST_DATA) });
            let ab_settype = (used_slots < 4).then(|| w.define_abbrev(&abbrev_cst_settype));
            let mut cur_ty = None;
            for &ci in &const_order {
                let c = &self.consts[ci];
                let t = self.const_ty(ci);
                if cur_ty != Some(t) {
                    if let Some(ab) = ab_settype {
                        w.emit_abbrev(ab, &abbrev_cst_settype, &[ty_id(t)]);
                    } else {
                        w.record(CST_CODE_SETTYPE, &[ty_id(t)]);
                    }
                    cur_ty = Some(t);
                }
                match c {
                    ConstDef::Int(_, v) => w.emit_abbrev(ab_int.unwrap(), ABBREV_CST_INT, &[signed(*v)]),
                    ConstDef::Float(_, bits) if *bits <= u32::MAX as u64 => w.emit_abbrev(ab_f32.unwrap(), ABBREV_CST_F32, &[*bits]),
                    ConstDef::Float(_, bits) => w.record(CST_CODE_FLOAT, &[*bits]),
                    ConstDef::Undef(_) => w.record(CST_CODE_UNDEF, &[]),
                    ConstDef::Null(_) => w.record(CST_CODE_NULL, &[]),
                    ConstDef::Aggregate(_, e) => {
                        operands.clear();
                        operands.extend(e.iter().map(|&v| abs(v)));
                        w.emit_abbrev(ab_agg.unwrap(), &abbrev_cst_agg, &operands);
                    }
                    ConstDef::DataI32(_, words) => {
                        operands.clear();
                        operands.extend(words.iter().map(|&x| x as u64));
                        w.emit_abbrev(ab_data.unwrap(), ABBREV_CST_DATA, &operands);
                    }
                }
            }
            w.end_block();
        }

        // Metadata.
        if !self.md.is_empty() || !self.named_md.is_empty() {
            let max_md_val = self
                .md
                .iter()
                .filter_map(|m| match m {
                    MdDef::Val(_, v) => Some(abs(*v)),
                    _ => None,
                })
                .max()
                .unwrap_or(0);
            let md_val_w = bit_width_u64(max_md_val);
            let md_idx_w = bit_width(self.md.len() + 1);
            let abbrev_md_val = [AbbrevOp::Literal(METADATA_VALUE as u64), AbbrevOp::Fixed(ty_w), AbbrevOp::Fixed(md_val_w)];
            let abbrev_md_node = [AbbrevOp::Literal(METADATA_NODE as u64), AbbrevOp::ArrayFixed(md_idx_w)];
            const ABBREV_MD_STR: &[AbbrevOp] = &[AbbrevOp::Literal(METADATA_STRING as u64), AbbrevOp::ArrayChar6];
            const ABBREV_MD_NAME: &[AbbrevOp] = &[AbbrevOp::Literal(METADATA_NAME as u64), AbbrevOp::ArrayChar6];
            w.enter_block(BLOCK_METADATA);
            let ab_val = w.define_abbrev(&abbrev_md_val);
            let ab_node = w.define_abbrev(&abbrev_md_node);
            let ab_str = w.define_abbrev(ABBREV_MD_STR);
            let ab_name = w.define_abbrev(ABBREV_MD_NAME);
            for m in &self.md {
                match m {
                    MdDef::Str(s) if is_char6(s) => {
                        operands.clear();
                        operands.extend(s.bytes().map(u64::from));
                        w.emit_abbrev(ab_str, ABBREV_MD_STR, &operands);
                    }
                    MdDef::Str(s) => w.record_str(METADATA_STRING, &[], s),
                    MdDef::Val(t, v) => w.emit_abbrev(ab_val, &abbrev_md_val, &[ty_id(*t), abs(*v)]),
                    MdDef::Node(e) => {
                        operands.clear();
                        operands.extend(e.iter().map(|m| m.map_or(0, |m| m.0 as u64 + 1)));
                        w.emit_abbrev(ab_node, &abbrev_md_node, &operands);
                    }
                }
            }
            for (name, nodes) in &self.named_md {
                if is_char6(name) {
                    operands.clear();
                    operands.extend(name.bytes().map(u64::from));
                    w.emit_abbrev(ab_name, ABBREV_MD_NAME, &operands);
                } else {
                    w.record_str(METADATA_NAME, &[], name);
                }
                operands.clear();
                operands.extend(nodes.iter().map(|m| m.0 as u64));
                w.record(METADATA_NAMED_NODE, &operands);
            }
            w.end_block();
        }

        // Module value symbol table: names of globals and functions.
        w.enter_block(BLOCK_VALUE_SYMTAB);
        let sym_w = bit_width_u64((n_globals + n_funcs).saturating_sub(1));
        let symbol_c6 = [AbbrevOp::Literal(VST_CODE_ENTRY as u64), AbbrevOp::Fixed(sym_w), AbbrevOp::ArrayChar6];
        let symbol_f8 = [AbbrevOp::Literal(VST_CODE_ENTRY as u64), AbbrevOp::Fixed(sym_w), AbbrevOp::ArrayFixed(8)];
        let ab_c6 = w.define_abbrev(&symbol_c6);
        let mut ab_f8 = None;
        let mut name = |id, s: &str| {
            operands.clear();
            operands.push(id);
            operands.extend(s.bytes().map(u64::from));
            if is_char6(s) {
                w.emit_abbrev(ab_c6, &symbol_c6, &operands);
            } else {
                let ab = *ab_f8.get_or_insert_with(|| w.define_abbrev(&symbol_f8));
                w.emit_abbrev(ab, &symbol_f8, &operands);
            }
        };
        for (i, g) in self.globals.iter().enumerate() {
            if let Some(k) = gmap[i] {
                name(k, &g.name);
            }
        }
        for (i, f) in self.funcs.iter().enumerate() {
            if let Some(k) = fmap[i] {
                name(n_globals + k, &f.name);
            }
        }
        w.end_block();

        // BLOCKINFO lets the entry and its helpers use one set of abbreviations.
        let val_rel_w = bit_width_u64(max_inst_id);
        let bb_w = bit_width(max_blocks);
        let has_helpers = self.funcs.iter().zip(&fused).any(|(f, &used)| used && f.helper_body.is_some());
        let shared = has_helpers.then(|| {
            w.enter_block_with_width(BLOCK_BLOCKINFO, 4);
            w.record(BLOCKINFO_CODE_SETBID, &[BLOCK_FUNCTION as u64]);
            let ab = FuncAbbrevs::define(&mut w, ty_w, val_rel_w, bb_w);
            w.end_block();
            ab
        });
        w.enter_block_with_width(BLOCK_FUNCTION, 4);
        let ab = shared.unwrap_or_else(|| FuncAbbrevs::define(&mut w, ty_w, val_rel_w, bb_w));
        w.record(FUNC_CODE_DECLAREBLOCKS, &[order.len() as u64]);
        let mut inst_id = inst_base;
        for &b in &order {
            for k in 0..self.blocks[b].len() {
                let i = self.blocks[b][k] as usize;
                self.write_inst(&mut w, &ab, &self.insts[i], inst_id, &abs, tmap, &pos, &mut operands);
                if !self.is_void(self.insts[i].ty) {
                    inst_id += 1;
                }
            }
        }
        w.end_block();

        // The entry is declared when the Shader is created, before any helper.
        for (f, used) in self.funcs.iter().zip(&fused) {
            if let (true, Some(body)) = (used, &f.helper_body) {
                let local_abs = |v| match v {
                    Value::Inst(i) => inst_base + u64::from(i),
                    v => abs(v),
                };
                w.enter_block_with_width(BLOCK_FUNCTION, 4);
                let pos: Vec<_> = (0..body.blocks as u32).map(Some).collect();
                w.record(FUNC_CODE_DECLAREBLOCKS, &[body.blocks as u64]);
                let mut next = inst_base + u64::from(body.args);
                for inst in &body.instructions {
                    self.write_inst(&mut w, &ab, inst, next, &local_abs, tmap, &pos, &mut operands);
                    if !self.is_void(inst.ty) {
                        next += 1;
                    }
                }
                w.record(FUNC_CODE_INST_RET, &[next - local_abs(body.result)]);
                w.end_block();
            }
        }

        w.end_block(); // module
        w.finish()
    }

    fn is_void(&self, t: Ty) -> bool {
        matches!(self.types[t.0 as usize], TypeDef::Void)
    }

    /// `(gused, fused, cused)` liveness over reachable blocks (`order`) and metadata.
    fn live_values(&self, order: &[usize], pos: &[Option<u32>]) -> (Vec<bool>, Vec<bool>, Vec<bool>) {
        let mut gused = vec![false; self.globals.len()];
        let mut fused: Vec<bool> = self.funcs.iter().map(|f| f.defined).collect();
        let mut cused = vec![false; self.consts.len()];
        let mut work = Vec::new();
        let mark = |v: Value, g: &mut [bool], f: &mut [bool], c: &mut [bool], w: &mut Vec<Value>| match v {
            Value::Global(i) if !g[i as usize] => { g[i as usize] = true; w.push(v); }
            Value::Func(i) if !f[i as usize] => { f[i as usize] = true; w.push(v); }
            Value::Const(i) if !c[i as usize] => { c[i as usize] = true; w.push(v); }
            _ => {}
        };
        for &b in order {
            for &i in &self.blocks[b] {
                match &self.insts[i as usize].op {
                    Op::Call(f, args) => {
                        mark(Value::Func(*f), &mut gused, &mut fused, &mut cused, &mut work);
                        args.iter().for_each(|&a| mark(a, &mut gused, &mut fused, &mut cused, &mut work));
                    }
                    Op::Phi(inc) => for &(v, pred) in inc {
                        if pos.get(pred.0 as usize).copied().flatten().is_some() {
                            mark(v, &mut gused, &mut fused, &mut cused, &mut work);
                        }
                    },
                    op => op.for_each_operand(|v| mark(v, &mut gused, &mut fused, &mut cused, &mut work)),
                }
            }
        }
        for m in &self.md {
            if let MdDef::Val(_, v) = m { mark(*v, &mut gused, &mut fused, &mut cused, &mut work); }
        }
        while let Some(v) = work.pop() {
            match v {
                Value::Func(f) => if let Some(body) = &self.funcs[f as usize].helper_body {
                    for inst in &body.instructions {
                        if let Op::Call(callee, _) = &inst.op {
                            mark(Value::Func(*callee), &mut gused, &mut fused, &mut cused, &mut work);
                        }
                        inst.op.for_each_operand(|v| mark(v, &mut gused, &mut fused, &mut cused, &mut work));
                    }
                    mark(body.result, &mut gused, &mut fused, &mut cused, &mut work);
                },
                Value::Global(g) => if let Some(init) = self.globals[g as usize].init {
                    mark(init, &mut gused, &mut fused, &mut cused, &mut work);
                },
                Value::Const(c) => if let ConstDef::Aggregate(_, elems) = &self.consts[c as usize] {
                    elems.iter().for_each(|&e| mark(e, &mut gused, &mut fused, &mut cused, &mut work));
                },
                _ => {}
            }
        }
        (gused, fused, cused)
    }

    fn const_ty(&self, c: usize) -> Ty {
        match &self.consts[c] {
            ConstDef::Int(t, _)
            | ConstDef::Float(t, _)
            | ConstDef::Undef(t)
            | ConstDef::Null(t)
            | ConstDef::Aggregate(t, _)
            | ConstDef::DataI32(t, _) => *t,
        }
    }

    /// Dense mapping from module `Ty` to emitted type-table index plus the ordered list of live
    /// type indices. Every type is interned bottom-up, so child indices are strictly smaller than
    /// parent indices and a single reverse pass computes transitive closure.
    fn live_types(&self, order: &[usize], gused: &[bool], fused: &[bool], cused: &[bool]) -> (Vec<Option<u64>>, Vec<usize>) {
        let mut tused = vec![false; self.types.len()];
        for (i, &u) in gused.iter().enumerate() {
            if u {
                tused[self.globals[i].ty.0 as usize] = true;
            }
        }
        for (i, &u) in fused.iter().enumerate() {
            if u {
                tused[self.funcs[i].ty.0 as usize] = true;
            }
        }
        for (i, &u) in cused.iter().enumerate() {
            if u {
                tused[self.const_ty(i).0 as usize] = true;
            }
        }
        for m in &self.md {
            if let MdDef::Val(t, _) = m {
                tused[t.0 as usize] = true;
            }
        }
        let mark_inst = |inst: &InstDef, is_entry: bool, tused: &mut [bool]| match &inst.op {
            Op::Cast(_, _, t) => tused[t.0 as usize] = true,
            Op::Phi(_) | Op::Load(..) | Op::CallOutput { .. } => tused[inst.ty.0 as usize] = true,
            Op::Gep(p, _) if is_entry => {
                let pt = self.value_ty(*p);
                let (src, _) = self.pointee_of(pt).unwrap_or((pt, 0));
                tused[src.0 as usize] = true;
            }
            Op::Alloca(t, n, _) if is_entry => {
                tused[t.0 as usize] = true;
                tused[self.value_ty(*n).0 as usize] = true;
            }
            Op::Switch(v, _, _) if is_entry => {
                tused[self.value_ty(*v).0 as usize] = true;
            }
            _ => {}
        };
        for &b in order {
            for &i in &self.blocks[b] {
                mark_inst(&self.insts[i as usize], true, &mut tused);
            }
        }
        for (f, &u) in self.funcs.iter().zip(fused) {
            if let (true, Some(body)) = (u, &f.helper_body) {
                for inst in &body.instructions {
                    mark_inst(inst, false, &mut tused);
                }
            }
        }
        for i in (0..self.types.len()).rev() {
            if !tused[i] {
                continue;
            }
            match &self.types[i] {
                TypeDef::Ptr(p, _) => tused[p.0 as usize] = true,
                TypeDef::Array(_, e) => tused[e.0 as usize] = true,
                TypeDef::Func(r, params) => {
                    tused[r.0 as usize] = true;
                    for &p in params {
                        tused[p.0 as usize] = true;
                    }
                }
                TypeDef::Struct(_, elems) => {
                    for &e in elems {
                        tused[e.0 as usize] = true;
                    }
                }
                _ => {}
            }
        }
        let mut tmap = vec![None; self.types.len()];
        let mut live = Vec::with_capacity(self.types.len());
        for (i, &u) in tused.iter().enumerate() {
            if u {
                tmap[i] = Some(live.len() as u64);
                live.push(i);
            }
        }
        (tmap, live)
    }

    fn write_types(&self, w: &mut BitWriter, live_tys: &[usize], tmap: &[Option<u64>], ty_w: u32) {
        let tid = |t: Ty| tmap[t.0 as usize].expect("use of a dropped type");
        let has_struct = live_tys.iter().any(|&i| matches!(self.types[i], TypeDef::Struct(Some(_), _)));
        let has_func = live_tys.iter().any(|&i| matches!(self.types[i], TypeDef::Func(..)));
        let has_ptr0 = live_tys.iter().any(|&i| matches!(self.types[i], TypeDef::Ptr(_, 0)));
        const ABBREV_STRUCT_NAME: &[AbbrevOp] = &[AbbrevOp::Literal(TYPE_CODE_STRUCT_NAME as u64), AbbrevOp::ArrayChar6];
        let abbrev_func = [AbbrevOp::Literal(TYPE_CODE_FUNCTION as u64), AbbrevOp::Literal(0), AbbrevOp::ArrayFixed(ty_w)];
        let abbrev_ptr0 = [AbbrevOp::Literal(TYPE_CODE_POINTER as u64), AbbrevOp::Fixed(ty_w), AbbrevOp::Literal(0)];
        let abbrev_struct_named = [AbbrevOp::Literal(TYPE_CODE_STRUCT_NAMED as u64), AbbrevOp::Literal(0), AbbrevOp::ArrayFixed(ty_w)];
        w.enter_block(BLOCK_TYPE);
        let ab_sname = has_struct.then(|| w.define_abbrev(ABBREV_STRUCT_NAME));
        let ab_func = has_func.then(|| w.define_abbrev(&abbrev_func));
        let ab_ptr0 = has_ptr0.then(|| w.define_abbrev(&abbrev_ptr0));
        let ab_snamed = has_struct.then(|| w.define_abbrev(&abbrev_struct_named));
        w.record(TYPE_CODE_NUMENTRY, &[live_tys.len() as u64]);
        let mut ops = Vec::new();
        for &i in live_tys {
            match &self.types[i] {
                TypeDef::Void => w.record(TYPE_CODE_VOID, &[]),
                TypeDef::Label => w.record(TYPE_CODE_LABEL, &[]),
                TypeDef::Metadata => w.record(TYPE_CODE_METADATA, &[]),
                TypeDef::Half => w.record(TYPE_CODE_HALF, &[]),
                TypeDef::Float => w.record(TYPE_CODE_FLOAT, &[]),
                TypeDef::Double => w.record(TYPE_CODE_DOUBLE, &[]),
                TypeDef::Int(n) => w.record(TYPE_CODE_INTEGER, &[*n as u64]),
                TypeDef::Ptr(p, 0) => w.emit_abbrev(ab_ptr0.unwrap(), &abbrev_ptr0, &[tid(*p)]),
                TypeDef::Ptr(p, a) => w.record(TYPE_CODE_POINTER, &[tid(*p), *a as u64]),
                TypeDef::Array(n, e) => w.record(TYPE_CODE_ARRAY, &[*n, tid(*e)]),
                TypeDef::Func(r, p) => {
                    ops.clear();
                    ops.push(tid(*r));
                    ops.extend(p.iter().map(|&t| tid(t)));
                    w.emit_abbrev(ab_func.unwrap(), &abbrev_func, &ops);
                }
                TypeDef::Struct(name, e) => {
                    match name {
                        Some(n) => {
                            if is_char6(n) {
                                ops.clear();
                                ops.extend(n.bytes().map(u64::from));
                                w.emit_abbrev(ab_sname.unwrap(), ABBREV_STRUCT_NAME, &ops);
                            } else {
                                w.record_str(TYPE_CODE_STRUCT_NAME, &[], n);
                            }
                            ops.clear();
                            ops.extend(e.iter().map(|&t| tid(t)));
                            w.emit_abbrev(ab_snamed.unwrap(), &abbrev_struct_named, &ops);
                        }
                        None => {
                            ops.clear();
                            ops.push(0);
                            ops.extend(e.iter().map(|&t| tid(t)));
                            w.record(TYPE_CODE_STRUCT_ANON, &ops);
                        }
                    }
                }
            }
        }
        w.end_block();
    }

    /// Successor blocks of block `b` (from its terminator, if any).
    fn successors_in<'a>(&self, b: usize, scratch: &'a mut Vec<Block>) -> &'a mut [Block] {
        scratch.clear();
        match self.blocks[b].last().map(|&i| &self.insts[i as usize].op) {
            Some(Op::Br(t)) => scratch.push(*t),
            Some(Op::CondBr(_, t, f)) => scratch.extend([*t, *f]),
            Some(Op::Switch(_, d, cases)) => {
                scratch.push(*d);
                scratch.extend(cases.iter().map(|c| c.1));
            }
            _ => {}
        }
        scratch
    }

    #[cfg(test)]
    fn successors(&self, b: usize) -> Vec<Block> {
        let mut edges = Vec::new();
        self.successors_in(b, &mut edges);
        edges
    }

    /// The written block order (reverse post-order from the entry block, which
    /// keeps the creation order where that is already a valid layout) and each
    /// block's position in it (`None`: unreachable, not written).
    fn block_layout(&self) -> (Vec<usize>, Vec<Option<u32>>) {
        let n = self.blocks.len();
        let mut seen = vec![false; n];
        let mut post = Vec::with_capacity(n);
        // Visit smaller block IDs first, as before. Mark on entry: an edge
        // pushed by an ancestor can also be reached from the current subtree.
        enum Step { Enter(usize), Leave(usize) }
        let mut stack = vec![Step::Enter(0)];
        let mut scratch = Vec::new();
        while let Some(step) = stack.pop() {
            match step {
                Step::Enter(b) if b < n && !seen[b] => {
                    seen[b] = true;
                    stack.push(Step::Leave(b));
                    let edges = self.successors_in(b, &mut scratch);
                    edges.sort_unstable_by_key(|t| std::cmp::Reverse(t.0));
                    stack.extend(edges.iter().map(|t| Step::Enter(t.0 as usize)));
                }
                Step::Leave(b) => post.push(b),
                Step::Enter(_) => {}
            }
        }
        post.reverse();
        let mut pos = vec![None; n];
        for (k, &b) in post.iter().enumerate() {
            pos[b] = Some(k as u32);
        }
        (post, pos)
    }

    /// Replaces every use of `old` by `new` in the entry's instructions and in
    /// metadata (e.g. to drop a trivial phi). `old` itself stays in its block.
    pub fn replace_all_uses(&mut self, old: Value, new: Value) {
        self.replace_uses(&HashMap::from([(old, new)]));
    }

    /// `replace_all_uses` for every `old → new` of `map` in one pass over the module: a use
    /// becomes the end of its chain (`a → b`, `b → c`: a use of `a` becomes `c`), as the same
    /// calls one at a time in order would leave it.
    pub fn replace_uses(&mut self, map: &HashMap<Value, Value>) {
        if map.is_empty() {
            return;
        }
        let r = |v: &mut Value| {
            while let Some(&n) = map.get(v) {
                *v = n;
            }
        };
        for inst in &mut self.insts {
            match &mut inst.op {
                Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) | Op::Store(a, b, _) | Op::AtomicRmw(_, a, b) | Op::CallOutput { ptr: a, call: b } => {
                    r(a);
                    r(b)
                }
                Op::Cast(_, a, _) | Op::Extract(a, _) | Op::Load(a, _) | Op::CondBr(a, _, _) | Op::Alloca(_, a, _) => r(a),
                Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                    r(a);
                    r(b);
                    r(c)
                }
                Op::Call(_, args) => args.iter_mut().for_each(r),
                Op::Phi(inc) => inc.iter_mut().for_each(|(v, _)| r(v)),
                Op::Gep(p, idx) => {
                    r(p);
                    idx.iter_mut().for_each(r)
                }
                Op::Switch(v, _, cases) => {
                    r(v);
                    cases.iter_mut().for_each(|(c, _)| r(c))
                }
                Op::Br(_) | Op::Ret | Op::Unreachable => {}
            }
        }
        for m in &mut self.md {
            if let MdDef::Val(_, v) = m {
                r(v);
            }
        }
    }

    fn write_inst(
        &self,
        w: &mut BitWriter,
        ab: &FuncAbbrevs,
        inst: &InstDef,
        inst_id: u64,
        abs: &dyn Fn(Value) -> u64,
        tmap: &[Option<u64>],
        pos: &[Option<u32>],
        ops: &mut Vec<u64>,
    ) {
        let tid = |t: Ty| tmap[t.0 as usize].expect("use of a dropped type");
        // Relative operand; forward references are only legal in phis.
        let rel = |v: Value| -> u64 {
            let a = abs(v);
            if a >= inst_id {
                self.fail(format!("forward reference to value {a} at instruction {inst_id} (blocks must be in dominance order)"));
                return 1;
            }
            inst_id - a
        };
        let bb = |b: Block| match pos.get(b.0 as usize).copied().flatten() {
            Some(p) => p as u64,
            None => {
                self.fail(format!("branch to missing block {}", b.0));
                0
            }
        };
        ops.clear();
        match &inst.op {
            Op::Bin(op, a, b, flags) => {
                if *flags == 0 {
                    w.emit_abbrev(ab.binop, ABBREV_BINOP, &[rel(*a), rel(*b), *op as u64]);
                } else {
                    ops.extend_from_slice(&[rel(*a), rel(*b), *op as u64, *flags]);
                    w.record(FUNC_CODE_INST_BINOP, ops);
                }
            }
            Op::Cast(op, v, t) => w.emit_abbrev(ab.cast, &ab.cast_ops, &[rel(*v), tid(*t), *op as u64]),
            Op::Cmp(p, a, b) => w.emit_abbrev(ab.cmp2, ABBREV_CMP2, &[rel(*a), rel(*b), *p as u64]),
            Op::Select(c, t, f) => w.emit_abbrev(ab.vselect, ABBREV_VSELECT, &[rel(*t), rel(*f), rel(*c)]),
            Op::Extract(a, idx) => w.emit_abbrev(ab.extract, ABBREV_EXTRACT, &[rel(*a), *idx as u64]),
            Op::Call(f, args) => {
                let fd = &self.funcs[*f as usize];
                ops.extend_from_slice(&[tid(fd.ty), rel(Value::Func(*f))]);
                ops.extend(args.iter().map(|&a| rel(a)));
                w.emit_abbrev(ab.call, &ab.call_ops, ops);
            }
            Op::Phi(inc) => {
                ops.push(tid(inst.ty));
                // incoming edges from unreachable (unwritten) blocks are dropped
                for &(v, b) in inc.iter().filter(|(_, b)| pos.get(b.0 as usize).copied().flatten().is_some()) {
                    ops.push(signed(inst_id as i64 - abs(v) as i64));
                    ops.push(bb(b));
                }
                w.emit_abbrev(ab.phi, &ab.phi_ops, ops);
            }
            Op::CallOutput { ptr, .. } => w.emit_abbrev(ab.load, &ab.load_ops, &[rel(*ptr), tid(inst.ty)]),
            Op::Load(p, align) => {
                let a = if *align == 0 { 0 } else { align.trailing_zeros() as u64 + 1 };
                if a == 3 {
                    w.emit_abbrev(ab.load, &ab.load_ops, &[rel(*p), tid(inst.ty)]);
                } else {
                    w.record(FUNC_CODE_INST_LOAD, &[rel(*p), tid(inst.ty), a, 0]);
                }
            }
            Op::Store(p, v, align) => {
                let a = if *align == 0 { 0 } else { align.trailing_zeros() as u64 + 1 };
                if a == 3 {
                    w.emit_abbrev(ab.store, ABBREV_STORE, &[rel(*p), rel(*v)]);
                } else {
                    w.record(FUNC_CODE_INST_STORE, &[rel(*p), rel(*v), a, 0]);
                }
            }
            Op::Gep(p, idx) => {
                let pt = self.value_ty(*p);
                let (src, _) = self.pointee_of(pt).unwrap_or((pt, 0));
                ops.extend_from_slice(&[tid(src), rel(*p)]);
                ops.extend(idx.iter().map(|&v| rel(v)));
                w.emit_abbrev(ab.gep, &ab.gep_ops, ops);
            }
            Op::AtomicRmw(op, p, v) => {
                // [ptr, val, op, vol, ordering, synchscope (crossthread = 1)]
                w.record(FUNC_CODE_INST_ATOMICRMW, &[rel(*p), rel(*v), *op as u64, 0, ORDERING_SEQCST, 1])
            }
            Op::CmpXchg(p, c, n) => {
                // [ptr, cmp, new, vol, success ordering, synchscope, failure ordering, weak]
                w.record(FUNC_CODE_INST_CMPXCHG, &[rel(*p), rel(*c), rel(*n), 0, ORDERING_SEQCST, 1, ORDERING_SEQCST, 0])
            }
            Op::Alloca(t, n, align) => {
                // [instty, opty, size (absolute value id), align record (log2 + 1 | explicit type)]
                let i32t = self.value_ty(*n);
                let a = align.trailing_zeros() as u64 + 1;
                w.record(FUNC_CODE_INST_ALLOCA, &[tid(*t), tid(i32t), abs(*n), a | 1 << 6])
            }
            Op::Br(b) => w.emit_abbrev(ab.br, &ab.br_ops, &[bb(*b)]),
            Op::CondBr(c, t, f) => w.emit_abbrev(ab.condbr, &ab.condbr_ops, &[bb(*t), bb(*f), rel(*c)]),
            Op::Switch(v, d, cases) => {
                ops.extend_from_slice(&[tid(self.value_ty(*v)), rel(*v), bb(*d)]);
                for &(c, b) in cases {
                    ops.push(abs(c));
                    ops.push(bb(b));
                }
                w.record(FUNC_CODE_INST_SWITCH, ops)
            }
            Op::Ret => w.record(FUNC_CODE_INST_RET, &[]),
            Op::Unreachable => w.record(FUNC_CODE_INST_UNREACHABLE, &[]),
        }
    }

    /// `type_of` without interning (writer side; pointer types already exist).
    fn value_ty(&self, v: Value) -> Ty {
        match v {
            Value::Global(g) => self.globals[g as usize].ptr,
            Value::Func(f) => self.type_ids[&TypeDef::Ptr(self.funcs[f as usize].ty, 0)],
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Int(t, _)
                | ConstDef::Float(t, _)
                | ConstDef::Undef(t)
                | ConstDef::Null(t)
                | ConstDef::Aggregate(t, _)
                | ConstDef::DataI32(t, _) => *t,
            },
            Value::Inst(i) => self.insts[i as usize].ty,
        }
    }
}

// LLVMBitCodes.h (3.7)
const BLOCK_BLOCKINFO: u32 = 0;
const BLOCKINFO_CODE_SETBID: u32 = 1;
const BLOCK_MODULE: u32 = 8;
const BLOCK_PARAMATTR: u32 = 9;
const BLOCK_PARAMATTR_GROUP: u32 = 10;
const BLOCK_CONSTANTS: u32 = 11;
const BLOCK_FUNCTION: u32 = 12;
const BLOCK_VALUE_SYMTAB: u32 = 14;
const BLOCK_METADATA: u32 = 15;
const BLOCK_TYPE: u32 = 17;

const MODULE_CODE_VERSION: u32 = 1;
const MODULE_CODE_TRIPLE: u32 = 2;
const MODULE_CODE_DATALAYOUT: u32 = 3;
const MODULE_CODE_GLOBALVAR: u32 = 7;
const MODULE_CODE_FUNCTION: u32 = 8;

const PARAMATTR_CODE_ENTRY: u32 = 2;
const PARAMATTR_GRP_CODE_ENTRY: u32 = 3;
const ATTR_NODUPLICATE: u64 = 12;
const ATTR_NOUNWIND: u64 = 18;
const ATTR_READNONE: u64 = 20;
const ATTR_READONLY: u64 = 21;

/// `bitc::ORDERING_SEQCST`: the bitcode code, not the in-memory
/// `AtomicOrdering::SequentiallyConsistent` (7), which LLVM's reader only
/// accepts because it maps unknown codes to seq_cst.
const ORDERING_SEQCST: u64 = 6;

const LINKAGE_EXTERNAL: u64 = 0;
const LINKAGE_INTERNAL: u64 = 3;

const TYPE_CODE_NUMENTRY: u32 = 1;
const TYPE_CODE_VOID: u32 = 2;
const TYPE_CODE_FLOAT: u32 = 3;
const TYPE_CODE_DOUBLE: u32 = 4;
const TYPE_CODE_LABEL: u32 = 5;
const TYPE_CODE_INTEGER: u32 = 7;
const TYPE_CODE_POINTER: u32 = 8;
const TYPE_CODE_HALF: u32 = 10;
const TYPE_CODE_ARRAY: u32 = 11;
const TYPE_CODE_METADATA: u32 = 16;
const TYPE_CODE_STRUCT_ANON: u32 = 18;
const TYPE_CODE_STRUCT_NAME: u32 = 19;
const TYPE_CODE_STRUCT_NAMED: u32 = 20;
const TYPE_CODE_FUNCTION: u32 = 21;

const CST_CODE_SETTYPE: u32 = 1;
const CST_CODE_NULL: u32 = 2;
const CST_CODE_UNDEF: u32 = 3;
const CST_CODE_INTEGER: u32 = 4;
const CST_CODE_FLOAT: u32 = 6;
const CST_CODE_AGGREGATE: u32 = 7;
const CST_CODE_DATA: u32 = 22;

const METADATA_STRING: u32 = 1;
const METADATA_VALUE: u32 = 2;
const METADATA_NODE: u32 = 3;
const METADATA_NAME: u32 = 4;
const METADATA_NAMED_NODE: u32 = 10;

const VST_CODE_ENTRY: u32 = 1;

const FUNC_CODE_DECLAREBLOCKS: u32 = 1;
const FUNC_CODE_INST_BINOP: u32 = 2;
const FUNC_CODE_INST_CAST: u32 = 3;
const FUNC_CODE_INST_RET: u32 = 10;
const FUNC_CODE_INST_BR: u32 = 11;
const FUNC_CODE_INST_SWITCH: u32 = 12;
const FUNC_CODE_INST_UNREACHABLE: u32 = 15;
const FUNC_CODE_INST_PHI: u32 = 16;
const FUNC_CODE_INST_ALLOCA: u32 = 19;
const FUNC_CODE_INST_LOAD: u32 = 20;
const FUNC_CODE_INST_EXTRACTVAL: u32 = 26;
const FUNC_CODE_INST_CMP2: u32 = 28;
const FUNC_CODE_INST_VSELECT: u32 = 29;
const FUNC_CODE_INST_CALL: u32 = 34;
const FUNC_CODE_INST_ATOMICRMW: u32 = 38;
const FUNC_CODE_INST_GEP: u32 = 43;
const FUNC_CODE_INST_STORE: u32 = 44;
const FUNC_CODE_INST_CMPXCHG: u32 = 46;

fn bit_width(count: usize) -> u32 {
    if count <= 1 { 1 } else { 32 - ((count - 1) as u32).leading_zeros() }
}

fn bit_width_u64(max_val: u64) -> u32 {
    if max_val == 0 { 1 } else { (64 - max_val.leading_zeros()).min(32) }
}

const ABBREV_BINOP: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_BINOP as u64), AbbrevOp::Vbr(4), AbbrevOp::Vbr(4), AbbrevOp::Fixed(4)];
const ABBREV_CMP2: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_CMP2 as u64), AbbrevOp::Vbr(3), AbbrevOp::Vbr(5), AbbrevOp::Fixed(6)];
const ABBREV_VSELECT: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_VSELECT as u64), AbbrevOp::Vbr(4), AbbrevOp::Vbr(5), AbbrevOp::Vbr(3)];
const ABBREV_EXTRACT: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_EXTRACTVAL as u64), AbbrevOp::Vbr(2), AbbrevOp::Vbr(2)];
const ABBREV_STORE: &[AbbrevOp] = &[AbbrevOp::Literal(FUNC_CODE_INST_STORE as u64), AbbrevOp::Vbr(2), AbbrevOp::Vbr(4), AbbrevOp::Literal(3), AbbrevOp::Literal(0)];

struct FuncAbbrevs {
    binop: u32,
    cast: u32,
    cast_ops: [AbbrevOp; 4],
    cmp2: u32,
    vselect: u32,
    extract: u32,
    load: u32,
    load_ops: [AbbrevOp; 5],
    store: u32,
    br: u32,
    br_ops: [AbbrevOp; 2],
    condbr: u32,
    condbr_ops: [AbbrevOp; 4],
    call: u32,
    call_ops: [AbbrevOp; 6],
    phi: u32,
    phi_ops: [AbbrevOp; 3],
    gep: u32,
    gep_ops: [AbbrevOp; 5],
}

impl FuncAbbrevs {
    fn define(w: &mut BitWriter, ty_w: u32, val_rel_w: u32, bb_w: u32) -> Self {
        let cast_ops = [AbbrevOp::Literal(FUNC_CODE_INST_CAST as u64), AbbrevOp::Vbr(3), AbbrevOp::Fixed(ty_w), AbbrevOp::Fixed(4)];
        let load_ops = [AbbrevOp::Literal(FUNC_CODE_INST_LOAD as u64), AbbrevOp::Vbr(2), AbbrevOp::Fixed(ty_w), AbbrevOp::Literal(3), AbbrevOp::Literal(0)];
        let br_ops = [AbbrevOp::Literal(FUNC_CODE_INST_BR as u64), AbbrevOp::Fixed(bb_w)];
        let condbr_ops = [AbbrevOp::Literal(FUNC_CODE_INST_BR as u64), AbbrevOp::Fixed(bb_w), AbbrevOp::Fixed(bb_w), AbbrevOp::Vbr(2)];
        let call_ops = [
            AbbrevOp::Literal(FUNC_CODE_INST_CALL as u64),
            AbbrevOp::Literal(0),
            AbbrevOp::Literal(1 << 15),
            AbbrevOp::Fixed(ty_w),
            AbbrevOp::Fixed(val_rel_w),
            AbbrevOp::ArrayVbr(4),
        ];
        let phi_ops = [AbbrevOp::Literal(FUNC_CODE_INST_PHI as u64), AbbrevOp::Fixed(ty_w), AbbrevOp::ArrayVbr(5)];
        let gep_ops = [
            AbbrevOp::Literal(FUNC_CODE_INST_GEP as u64),
            AbbrevOp::Literal(1),
            AbbrevOp::Fixed(ty_w),
            AbbrevOp::Fixed(val_rel_w),
            AbbrevOp::ArrayVbr(5),
        ];
        Self {
            binop: w.define_abbrev(ABBREV_BINOP),
            cast: w.define_abbrev(&cast_ops),
            cast_ops,
            cmp2: w.define_abbrev(ABBREV_CMP2),
            vselect: w.define_abbrev(ABBREV_VSELECT),
            extract: w.define_abbrev(ABBREV_EXTRACT),
            load: w.define_abbrev(&load_ops),
            load_ops,
            store: w.define_abbrev(ABBREV_STORE),
            br: w.define_abbrev(&br_ops),
            br_ops,
            condbr: w.define_abbrev(&condbr_ops),
            condbr_ops,
            call: w.define_abbrev(&call_ops),
            call_ops,
            phi: w.define_abbrev(&phi_ops),
            phi_ops,
            gep: w.define_abbrev(&gep_ops),
            gep_ops,
        }
    }
}

// ------------------------------------------------------- introspection

/// What an instruction is, for analyses over the built function (e.g. the
/// signature dependency tables PSV0 carries).
#[derive(Debug, Clone)]
pub enum InstInfo<'a> {
    /// A call: callee name and arguments.
    Call(&'a str, &'a [Value]),
    Phi(&'a [(Value, Block)]),
    Load(Value),
    Store(Value, Value),
    /// An atomic write: pointer and value operands.
    Atomic(Vec<Value>),
    /// Any other value-producing instruction with its value operands.
    Other(Vec<Value>),
    /// A terminator: condition operand (if any) and successors.
    Term(Option<Value>, Vec<Block>),
}

impl Module {
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
    pub fn block_insts(&self, b: Block) -> &[u32] {
        &self.blocks[b.0 as usize]
    }
    pub(super) fn inst_op(&self, i: u32) -> &Op {
        &self.insts[i as usize].op
    }
    pub(super) fn func_name(&self, f: u32) -> &str {
        &self.funcs[f as usize].name
    }
    pub fn inst_info(&self, i: u32) -> InstInfo<'_> {
        match &self.insts[i as usize].op {
            Op::Call(f, args) => InstInfo::Call(&self.funcs[*f as usize].name, args),
            Op::Phi(list) => InstInfo::Phi(list),
            Op::Load(p, _) => InstInfo::Load(*p),
            Op::CallOutput { ptr, call } => InstInfo::Other(vec![*ptr, *call]),
            Op::Store(p, v, _) => InstInfo::Store(*p, *v),
            Op::Bin(_, a, b, _) | Op::Cmp(_, a, b) => InstInfo::Other(vec![*a, *b]),
            Op::Cast(_, v, _) | Op::Extract(v, _) => InstInfo::Other(vec![*v]),
            Op::Select(c, t, f) => InstInfo::Other(vec![*c, *t, *f]),
            Op::Gep(p, idx) => InstInfo::Other(std::iter::once(*p).chain(idx.iter().copied()).collect()),
            Op::AtomicRmw(_, p, v) => InstInfo::Atomic(vec![*p, *v]),
            Op::CmpXchg(p, c, n) => InstInfo::Atomic(vec![*p, *c, *n]),
            Op::Alloca(..) => InstInfo::Other(Vec::new()),
            Op::Br(b) => InstInfo::Term(None, vec![*b]),
            Op::CondBr(c, t, f) => InstInfo::Term(Some(*c), vec![*t, *f]),
            Op::Switch(v, d, cases) => InstInfo::Term(Some(*v), std::iter::once(*d).chain(cases.iter().map(|c| c.1)).collect()),
            Op::Ret | Op::Unreachable => InstInfo::Term(None, Vec::new()),
        }
    }
    /// Whether an instruction of the entry function produces or consumes a
    /// value of type `t` (the shader-flag rules key off instruction types).
    /// The 64-bit integer and double types, if already interned (lookup
    /// without adding them to the type table).
    pub fn existing_i64_f64(&self) -> (Option<Ty>, Option<Ty>) {
        (self.type_ids.get(&TypeDef::Int(64)).copied(), self.type_ids.get(&TypeDef::Double).copied())
    }
    /// Whether the entry uses a D3D11.1 double extension through plain
    /// instructions: double `fdiv`, or conversions between double and
    /// integers (DXC's shader-flag rules; `Fma` is flagged by its helper).
    pub fn uses_double_extensions(&self) -> bool {
        let Some(f64) = self.type_ids.get(&TypeDef::Double).copied() else { return false };
        self.blocks.iter().flatten().any(|&i| {
            let d = &self.insts[i as usize];
            match &d.op {
                Op::Bin(BinOp::UDiv | BinOp::SDiv, ..) => d.ty == f64,
                Op::Cast(CastOp::FPToUI | CastOp::FPToSI, v, _) => self.value_ty(*v) == f64,
                Op::Cast(CastOp::UIToFP | CastOp::SIToFP, _, t) => *t == f64,
                _ => false,
            }
        })
    }
    pub fn insts_use_type(&self, t: Ty) -> bool {
        self.blocks.iter().flatten().any(|&i| {
            let d = &self.insts[i as usize];
            if d.ty == t {
                return true;
            }
            let ops: Vec<Value> = match self.inst_info(i) {
                InstInfo::Call(_, a) => a.to_vec(),
                InstInfo::Phi(l) => l.iter().map(|p| p.0).collect(),
                InstInfo::Load(p) => vec![p],
                InstInfo::Store(p, v) => vec![p, v],
                InstInfo::Atomic(v) | InstInfo::Other(v) => v,
                InstInfo::Term(c, _) => c.into_iter().collect(),
            };
            ops.into_iter().any(|v| self.value_ty(v) == t)
        })
    }
    /// True if any surviving `dx.op.annotateHandle` call carries the `IsROV` flag (`0x2000`).
    pub fn has_rov_handle(&self) -> bool {
        self.blocks.iter().flatten().any(|&i| {
            let Op::Call(f, args) = &self.insts[i as usize].op else { return false };
            if self.funcs[*f as usize].name != "dx.op.annotateHandle" || args.len() < 3 {
                return false;
            }
            let Value::Const(c) = args[2] else { return false };
            let ConstDef::Aggregate(_, fields) = &self.consts[c as usize] else { return false };
            fields.first().and_then(|&p0| self.const_u64(p0)).is_some_and(|w| w & 0x2000 != 0)
        })
    }
    /// Scan surviving instructions in reachable blocks for call/atomic features that must stay in
    /// sync with DXIL shader flags after optimization/DCE: `(double_fma, res_heap, smp_heap,
    /// i64_atomic_gs, i64_atomic_res, uav_tex_load)`.
    pub fn live_feature_scan(&self, i64: Option<Ty>) -> (bool, bool, bool, bool, bool, bool) {
        let mut has_double_fma = false;
        let mut has_res_heap = false;
        let mut has_smp_heap = false;
        let mut has_i64_atomic_gs = false;
        let mut has_i64_atomic_res = false;
        let mut has_uav_tex_load = false;
        for &i in self.blocks.iter().flatten() {
            let d = &self.insts[i as usize];
            match &d.op {
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    if matches!(name, SCALAR_HEAP_WORD | SCALAR_HEAP_PAIR | SCALAR_HEAP_QUAD | RAW_HEAP_QUAD) {
                        has_res_heap = true;
                    } else if name == "dx.op.createHandleFromHeap" && args.len() >= 3 {
                        if self.const_u64(args[2]) == Some(0) {
                            has_res_heap = true;
                        } else {
                            has_smp_heap = true;
                        }
                    } else if name == "dx.op.tertiary.f64" && args.first().and_then(|&a| self.const_u64(a)) == Some(47) {
                        has_double_fma = true;
                    } else if matches!(name, "dx.op.atomicBinOp.i64" | "dx.op.atomicCompareExchange.i64") {
                        has_i64_atomic_res = true;
                    } else if name.starts_with("dx.op.textureLoad")
                        && args.get(2).is_some_and(|&mip| matches!(mip, Value::Const(c) if matches!(self.consts[c as usize], ConstDef::Undef(_))))
                    {
                        has_uav_tex_load = true;
                    }
                }
                // (a cmpxchg's type is the `{ T, i1 }` pair: T is its compared value's)
                Op::AtomicRmw(..) if i64 == Some(d.ty) => {
                    has_i64_atomic_gs = true;
                }
                Op::CmpXchg(_, cmp, _) if i64 == Some(self.value_ty(*cmp)) => {
                    has_i64_atomic_gs = true;
                }
                _ => {}
            }
        }
        (has_double_fma, has_res_heap, has_smp_heap, has_i64_atomic_gs, has_i64_atomic_res, has_uav_tex_load)
    }
    /// The `f32` value of a float constant (also unwraps `bitcast i32_const to float`).
    pub fn const_f32(&self, v: Value) -> Option<f32> {
        match v {
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Float(t, bits) if matches!(self.types[t.0 as usize], TypeDef::Float) => Some(f32::from_bits(*bits as u32)),
                _ => None,
            },
            Value::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(CastOp::BitCast, src, to) if matches!(self.types[to.0 as usize], TypeDef::Float) => {
                    self.const_u64(src).map(|b| f32::from_bits(b as u32))
                }
                _ => None,
            },
            _ => None,
        }
    }
    /// The operator and operands of `v` if it is a binary instruction.
    pub fn bin_of(&self, v: Value) -> Option<(BinOp, Value, Value)> {
        match v {
            Value::Inst(i) => match self.insts[i as usize].op {
                Op::Bin(op, a, b, _) => Some((op, a, b)),
                _ => None,
            },
            _ => None,
        }
    }
    /// The condition and arms of `v` if it is a `select`.
    pub fn select_of(&self, v: Value) -> Option<(Value, Value, Value)> {
        match v {
            Value::Inst(i) => match self.insts[i as usize].op {
                Op::Select(c, t, f) => Some((c, t, f)),
                _ => None,
            },
            _ => None,
        }
    }
    /// The integer value of a constant (zero-extended from its width).
    pub fn const_u64(&self, v: Value) -> Option<u64> {
        match v {
            Value::Const(c) => match &self.consts[c as usize] {
                ConstDef::Int(t, x) => {
                    let w = self.int_width(*t)?;
                    Some(if w >= 64 { *x as u64 } else { (*x as u64) & ((1u64 << w) - 1) })
                }
                _ => None,
            },
            _ => None,
        }
    }
}

impl Module {
    /// `getelementptr inbounds` through arrays and structs (struct indices
    /// must be constants).
    pub fn gep_fields(&mut self, ptr: Value, idx: &[Value]) -> Value {
        let pt = self.type_of(ptr);
        let (mut t, space) = self.pointee(pt);
        for &i in &idx[1..] {
            let next = match &self.types[t.0 as usize] {
                TypeDef::Array(_, e) => Ok(*e),
                TypeDef::Struct(_, f) => self
                    .const_u64(i)
                    .and_then(|k| f.get(k as usize).copied())
                    .ok_or_else(|| format!("gep: struct field {i:?} of {:?}", self.types[t.0 as usize])),
                other => Err(format!("gep into {other:?}")),
            };
            match next {
                Ok(n) => t = n,
                Err(e) => {
                    self.fail(e);
                    break;
                }
            }
        }
        let rt = self.ptr(t, space);
        self.push(Op::Gep(ptr, idx.to_vec()), rt)
    }

    /// Allocation size of a type under the DXIL data layout (scalars below
    /// 32 bits are 32-bit aligned).
    pub fn alloc_size(&self, t: Ty) -> u64 {
        self.size_align(t, false).0
    }
    /// Allocation size under the native 16-bit data layout (`i8:8`,
    /// `i16:16`, `f16:16`) when `native16`, else the 32-bit-aligned one.
    pub fn alloc_size_layout(&self, t: Ty, native16: bool) -> u64 {
        self.size_align(t, native16).0
    }
    fn size_align(&self, t: Ty, native16: bool) -> (u64, u64) {
        match &self.types[t.0 as usize] {
            TypeDef::Int(w) if *w > 32 => (8, 8),
            TypeDef::Int(8) if native16 => (1, 1),
            TypeDef::Int(16) | TypeDef::Half if native16 => (2, 2),
            TypeDef::Double => (8, 8),
            TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Ptr(..) => (4, 4),
            TypeDef::Array(n, e) => {
                let (s, a) = self.size_align(*e, native16);
                (n * s, a)
            }
            TypeDef::Struct(_, f) => {
                let (mut off, mut al) = (0u64, 1u64);
                for &x in f {
                    let (s, a) = self.size_align(x, native16);
                    off = off.div_ceil(a) * a + s;
                    al = al.max(a);
                }
                (off.div_ceil(al) * al, al)
            }
            _ => (0, 1),
        }
    }
    /// Total allocation size of the global variables in `addrspace`
    /// (3: thread-group shared memory).
    pub fn global_bytes(&self, addrspace: u32) -> u64 {
        self.global_bytes_layout(addrspace, false)
    }
    /// [`Module::global_bytes`] under the native 16-bit layout when `native16`.
    pub fn global_bytes_layout(&self, addrspace: u32, native16: bool) -> u64 {
        self.globals.iter().filter(|g| g.addrspace == addrspace).map(|g| self.alloc_size_layout(g.ty, native16)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::dxil::{container::Stage, shader::{self, Shader}, validate};

    /// The split-wave rendezvous, once written into its caller (`inline_helpers`), keeps the shape
    /// dxil-spirv and NVIDIA's compiler need: one loop with one back edge and one exit, every
    /// atomic behind the first-lane branch, both group-shared fences on the participating path
    /// only (the no-partner edge skips them), and no helper call or function left.
    #[test]
    fn inlined_rendezvous_is_one_loop_with_one_exit_and_first_lane_atomics() {
        let mut m = Module::new();
        m.define_entry("main");
        let word = m.i32();
        let own = m.global("own", word, 3, None, false, 4);
        let other = m.global("other", word, 3, None, false, 4);
        let epoch = m.i32c(1);
        let partners = m.i32c(32);
        let prior = m.i32c(0);
        let status = m.spin_wait(own, other, epoch, partners, prior, 1 << 20, false);
        m.store(own, status, 4);
        m.ret();
        m.inline_helpers();
        let (order, pos) = m.block_layout();
        let op = |m: &Module, i: u32| m.insts[i as usize].op.clone();
        let calls = |m: &Module, name: &str| -> Vec<(usize, u32)> {
            order.iter().flat_map(|&b| m.blocks[b].iter().map(move |&i| (b, i)))
                .filter(|&(_, i)| matches!(op(m, i), Op::Call(f, _) if m.funcs[f as usize].name == name)).collect()
        };
        assert!(calls(&m, SPIN_WAIT).is_empty(), "the rendezvous is still a call");
        assert!(m.funcs.iter().all(|f| f.helper_body.is_none()));

        // one back edge (to a block holding the poll counter's phi) and one edge out of the loop
        let back: Vec<(usize, usize)> = order.iter()
            .flat_map(|&u| m.successors(u).into_iter().map(move |v| (u, v.0 as usize)))
            .filter(|&(u, v)| pos[v].unwrap() <= pos[u].unwrap()).collect();
        assert_eq!(back.len(), 1, "one back edge: {back:?}");
        let (latch, header) = back[0];
        assert!(matches!(op(&m, m.blocks[header][0]), Op::Phi(_)), "the loop header starts with the poll counter");
        // the loop: the header and every block that reaches the latch without passing the header
        let mut body = vec![header, latch];
        let mut work = vec![latch];
        while let Some(x) = work.pop() {
            for &p in &order {
                if x != header && m.successors(p).contains(&Block(x as u32)) && !body.contains(&p) {
                    body.push(p);
                    work.push(p);
                }
            }
        }
        let exits: Vec<(usize, usize)> = body.iter()
            .flat_map(|&u| m.successors(u).into_iter().map(move |v| (u, v.0 as usize)))
            .filter(|(_, v)| !body.contains(v)).collect();
        assert_eq!(exits.len(), 1, "one way out of the polling loop: {exits:?}");

        // every atomic sits in a block entered only from a branch on the first lane
        let first = calls(&m, "dx.op.waveIsFirstLane");
        assert_eq!(first.len(), 1);
        let first = Value::Inst(first[0].1);
        let preds = |b: usize| -> Vec<usize> { order.iter().copied().filter(|&p| m.successors(p).contains(&Block(b as u32))).collect() };
        let mut atomics = 0;
        for &b in &order {
            for &i in &m.blocks[b] {
                if !matches!(op(&m, i), Op::AtomicRmw(..) | Op::CmpXchg(..)) {
                    continue;
                }
                atomics += 1;
                let p = preds(b);
                assert_eq!(p.len(), 1, "atomic block {b}: one predecessor");
                let term = *m.blocks[p[0]].last().unwrap();
                assert!(matches!(op(&m, term), Op::CondBr(c, t, _) if t.0 as usize == b && (c == first || {
                    // (the timeout CAS: first lane and out of budget)
                    matches!(c, Value::Inst(ci) if matches!(op(&m, ci), Op::Bin(BinOp::And, _, f, _) if f == first))
                })), "atomic block {b} is not behind the first-lane branch");
            }
        }
        assert_eq!(atomics, 3, "the arrival add, the poll and the timeout CAS");

        // two fences, on the participating path only; the no-partner edge goes around both
        let fences = calls(&m, "dx.op.barrier");
        assert_eq!(fences.len(), 2);
        let entry_fence = fences.iter().map(|&(b, _)| b).min_by_key(|&b| pos[b]).unwrap();
        let p = preds(entry_fence);
        assert_eq!(p.len(), 1);
        let Op::CondBr(_, t, skip) = op(&m, *m.blocks[p[0]].last().unwrap()) else { panic!("participation is a branch") };
        assert_eq!(t.0 as usize, entry_fence);
        let skip = skip.0 as usize;
        assert!(!fences.iter().any(|&(b, _)| b == skip), "the no-partner edge passes no fence");
        assert!(matches!(op(&m, m.blocks[skip][0]), Op::Phi(_)), "it joins the participating path at the end");
    }

    #[test]
    fn register_word_cache_preserves_constant_ids() {
        let mut m = Module::new();
        let word = m.i32();
        for v in [u32::MAX, 0, 1, 254, 255, 0x8000_0000] {
            let direct = m.const_int(word, v as u64);
            assert_eq!(m.i32c(v), direct);
            assert_eq!(m.i32c(v), direct);
        }
        assert_eq!(m.consts.len(), 6);
    }

    #[test]
    fn repeated_dx_ops_check_names_and_parameter_types() {
        let mut m = Module::new();
        let word = m.i32();
        let operand = m.i32c(3);
        let flag = m.i1c(true);
        let declare = |m: &mut Module, op, name, suffix, arg| m.declare_dx_op(op, name, suffix, word, &[arg], FnAttrs::ReadNone);
        let first = declare(&mut m, 7, "a", Some("i32"), operand);
        assert_eq!(declare(&mut m, 7, "a", Some("i32"), operand), first);
        assert_ne!(declare(&mut m, 7, "b", Some("i32"), operand), first);
        assert_ne!(declare(&mut m, 7, "a", None, operand), first);
        assert_eq!(declare(&mut m, u32::MAX, "a", Some("i32"), operand), first);
        assert_eq!(declare(&mut m, 7, "a", Some("i32"), operand), first);
        assert!(m.error().is_none());
        declare(&mut m, 7, "a", Some("i32"), flag);
        assert!(m.error().unwrap().contains("redeclared with another type"));
    }

    #[test]
    fn scalar_accessors_reuse_ids_in_module_order() {
        let mut m = Module::new();
        let defs = [TypeDef::Int(64), TypeDef::Float, TypeDef::Int(8), TypeDef::Void, TypeDef::Int(32), TypeDef::Int(1)];
        let expected = defs.map(|def| m.ty(def));
        for _ in 0..2 {
            assert_eq!([m.i64(), m.f32(), m.i8(), m.void(), m.i32(), m.i1()], expected);
        }
        assert_eq!(m.types.len(), expected.len());
    }

    #[test]
    fn scalar_queries_leave_wide_types_absent() {
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let i = s.m.i32();
        assert_eq!(s.type_suffix(i), "i32");
        s.groupshared("scratch", i, 32);
        assert_eq!(s.m.existing_i64_f64(), (None, None));
    }

    #[test]
    fn block_layout_orders_shared_targets_and_back_edges_once() {
        let mut m = Module::new();
        let head = m.new_block();
        let latch = m.new_block();
        let exit = m.new_block();
        let dead = m.new_block();
        let (key, zero, one) = (m.i32c(3), m.i32c(0), m.i32c(1));
        m.switch(key, exit, &[(zero, head), (one, exit)]);
        m.set_block(head);
        m.br(latch);
        m.set_block(latch);
        let cond = m.i1c(true);
        m.cond_br(cond, head, exit);
        m.set_block(exit);
        m.ret();
        let (order, pos) = m.block_layout();
        assert_eq!(order, [0, head.0 as usize, latch.0 as usize, exit.0 as usize]);
        assert_eq!(pos[dead.0 as usize], None);
        assert_eq!(m.successors(0), [exit, head, exit]);
    }

    #[test]
    fn sign_extension_does_not_intern_unrelated_integer_types() {
        let mut wide = Module::new();
        let signed = wide.i32c(u32::MAX);
        let i64 = wide.i64();
        wide.cast(CastOp::SExt, signed, i64);
        assert!(!wide.type_ids.contains_key(&TypeDef::Int(1)));

        let mut narrow = Module::new();
        let bit = narrow.i1c(true);
        let i16 = narrow.int(16);
        narrow.cast(CastOp::SExt, bit, i16);
        assert!(!narrow.type_ids.contains_key(&TypeDef::Int(64)));
    }

    #[test]
    fn sign_extension_from_i1_to_i64_still_uses_i32() {
        let mut module = Module::new();
        let bit = module.i1c(true);
        let i64 = module.i64();
        module.cast(CastOp::SExt, bit, i64);

        let [first, second] = module.insts.as_slice() else { panic!("expected two casts") };
        assert!(matches!(first.op, Op::Cast(CastOp::SExt, source, ty)
            if source == bit && module.int_width(ty) == Some(32)));
        assert!(matches!(second.op, Op::Cast(CastOp::SExt, Value::Inst(0), ty) if ty == i64));
    }

    fn symtab_names(bc: &[u8]) -> Vec<String> {
        fn walk(b: &super::super::bitreader_tests::Block, out: &mut Vec<String>) {
            if b.id == BLOCK_VALUE_SYMTAB {
                out.extend(b.records_with(VST_CODE_ENTRY).iter().map(|ops| String::from_utf8(ops[1..].iter().map(|&x| x as u8).collect()).unwrap()));
            }
            b.blocks.iter().for_each(|c| walk(c, out));
        }
        let mut out = Vec::new();
        walk(&super::super::bitreader_tests::parse(bc), &mut out);
        out
    }

    #[test]
    fn unused_scalar_constants_produce_identical_bitcode() {
        let build = |with_dead: bool| {
            let mut m = Module::new();
            m.define_entry("main");
            let (entry, merge, i32) = (m.entry_block(), m.new_block(), m.i32());
            let (c_i, c_f, c_md) = (m.i32c(7), m.f32c(1.0f32.to_bits()), m.i32c(99));
            let _ = m.md_value(c_md);
            let sum = m.bin(BinOp::Add, c_i, c_i);
            let _ = m.fbin(BinOp::Add, c_f, c_f, fmf::NONE);
            m.br(merge); m.set_block(merge);
            let phi = m.phi(i32); m.add_incoming(phi, sum, entry); m.ret();
            let mut dead = Vec::new();
            if with_dead {
                for k in 0..256u32 { dead.extend([m.i32c(10_000 + k), m.f32c((2.0f32 + k as f32).to_bits())]); }
                let unreach = m.new_block(); m.set_block(unreach);
                let (c_u, c_phi) = (m.i32c(0xDEAD_0001), m.i32c(0xDEAD_0002));
                let _ = m.bin(BinOp::Add, c_u, c_u); m.br(merge);
                m.add_incoming(phi, c_phi, unreach); dead.extend([c_u, c_phi]);
            }
            (m, [c_i, c_f, c_md], dead)
        };
        let ((mut clean, _, _), (mut noisy, live, dead)) = (build(false), build(true));
        let (order, pos) = noisy.block_layout(); let (_, _, cused) = noisy.live_values(&order, &pos);
        for v in live { let Value::Const(c) = v else { unreachable!() }; assert!(cused[c as usize]); }
        for v in dead { let Value::Const(c) = v else { unreachable!() }; assert!(!cused[c as usize]); }
        assert_eq!(clean.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap(), noisy.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap());
    }

    #[test]
    fn dead_aggregate_does_not_retain_unused_global_while_live_global_init_is_kept() {
        let mut m = Module::new(); m.define_entry("main");
        let i32 = m.i32();
        let (inner_ty, p_i32) = (m.array(2, i32), m.ptr(i32, 0));
        let (outer_ty, dead_arr_ty) = (m.array(2, inner_ty), m.array(1, p_i32));
        let (a0, a1, a2, a3, z, d_val) = (m.i32c(11), m.i32c(22), m.i32c(33), m.i32c(44), m.i32c(0), m.i32c(77));
        let (r0, r1) = (m.aggregate(inner_ty, &[a0, a1]), m.aggregate(inner_ty, &[a2, a3]));
        let live_init = m.aggregate(outer_ty, &[r0, r1]);
        let g_live = m.global("live_tbl", outer_ty, 0, Some(live_init), true, 4);
        let p = m.gep(g_live, &[z, z, z]); let _ = m.load(p, 4); m.ret();
        let g_dead_inner = m.global("dead_inner_sym", i32, 0, Some(d_val), true, 4);
        let dead_agg = m.aggregate(dead_arr_ty, &[g_dead_inner]);
        let g_dead = m.global("dead_outer_sym", dead_arr_ty, 0, Some(dead_agg), true, 4);
        let (order, pos) = m.block_layout(); let (gused, _, cused) = m.live_values(&order, &pos);
        let (Value::Global(gl), Value::Global(gd), Value::Global(gdi)) = (g_live, g_dead, g_dead_inner) else { unreachable!() };
        assert!(gused[gl as usize] && !gused[gd as usize] && !gused[gdi as usize], "globals: {gused:?}");
        for v in [a0, a1, a2, a3, r0, r1, live_init, z] { let Value::Const(c) = v else { unreachable!() }; assert!(cused[c as usize]); }
        for v in [d_val, dead_agg] { let Value::Const(c) = v else { unreachable!() }; assert!(!cused[c as usize]); }
        let bc = m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap();
        assert_eq!(bc, m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap());
        let names = symtab_names(&bc);
        assert!(names.iter().any(|n| n == "live_tbl") && !names.iter().any(|n| n == "dead_outer_sym" || n == "dead_inner_sym"), "{names:?}");
    }

    #[test]
    fn abbreviated_function_records_preserve_prototype_and_attributes() {
        let mut m = Module::new();
        let entry = m.define_entry("main");
        let ty = m.funcs[entry as usize].ty;
        let decl = m.declare("other.π", ty, FnAttrs::NoDuplicate);
        m.call(decl, &[]);
        m.ret();
        let bc = m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap();
        assert_eq!(symtab_names(&bc), ["main", "other.π"]);
        let root = super::super::bitreader_tests::parse(&bc);
        let records = root.find(BLOCK_MODULE).unwrap().records_with(MODULE_CODE_FUNCTION);
        let ty = ty.0 as u64;
        assert_eq!(records, [
            &[ty, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0][..],
            &[ty, 0, 1, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0][..],
        ]);
    }

    #[test]
    fn dead_types_are_pruned_and_constants_are_grouped_by_type() {
        let mut m = Module::new();
        m.define_entry("main");
        let i32 = m.i32();
        let f32 = m.f32();
        let i8 = m.i8();
        // Unused struct, unused function, and unused constants of dead types.
        let _dead_struct = m.named_struct("dead.struct", &[i32, f32]);
        let dead_fn_ty = m.func_ty(i8, &[i32]);
        let _dead_fn = m.declare("dead.fn", dead_fn_ty, FnAttrs::ReadNone);
        // Live declaration: its function type is live, its function-pointer type is not.
        let live_fn_ty = m.func_ty(i32, &[i32]);
        let live_fn = m.declare("live.fn", live_fn_ty, FnAttrs::ReadNone);
        // Interleave i32 and f32 constants in creation order.
        let i0 = m.i32c(1);
        let f0 = m.f32c(1.0f32.to_bits());
        let i1 = m.i32c(2);
        let f1 = m.f32c(2.0f32.to_bits());
        let i2 = m.i32c(3);
        let s_i = m.bin(BinOp::Add, i0, i1);
        let s_i = m.bin(BinOp::Add, s_i, i2);
        let _ = m.call(live_fn, &[s_i]);
        let _ = m.fbin(BinOp::Add, f0, f1, fmf::NONE);
        m.ret();

        let bc = m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap();
        let root = super::super::bitreader_tests::parse(&bc);
        let module = root.find(BLOCK_MODULE).unwrap();
        let types = module.find(BLOCK_TYPE).unwrap();
        // Only Void, func(), i32, f32, func(i32)->i32 survive (no dead struct, no i8, no fn ptrs).
        assert_eq!(types.records_with(TYPE_CODE_STRUCT_NAME).len(), 0);
        assert_eq!(types.records_with(TYPE_CODE_POINTER).len(), 0);
        assert_eq!(types.records_with(TYPE_CODE_NUMENTRY), [&[5u64][..]]);
        // Interleaved i32 and f32 constants emit only two SETTYPE records (one per type).
        let consts = module.find(BLOCK_CONSTANTS).unwrap();
        assert_eq!(consts.records_with(CST_CODE_SETTYPE).len(), 2);
    }

    #[test]
    fn abbreviated_non_function_blocks_round_trip_char6_and_fallback_strings() {
        let mut m = Module::new();
        m.define_entry("main");
        let i32 = m.i32();
        let st = m.named_struct("dx.types.ResBind", &[i32, i32]);
        let non_c6 = m.named_struct("non-char6.type", &[i32]);
        let (a, b) = (m.i32c(7), m.i32c(11));
        let agg = m.aggregate(st, &[a, b]);
        let agg2 = m.aggregate(non_c6, &[a]);
        let md_c6 = m.md_str("SV_Position");
        let md_plain = m.md_str("with-dash");
        let md_v1 = m.md_value(agg);
        let md_v2 = m.md_value(agg2);
        let node = m.md_node(&[Some(md_c6), Some(md_plain), Some(md_v1), Some(md_v2), None]);
        m.named_md("dx.entryPoints", &[node]);
        m.ret();

        let bc = m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap();
        let root = super::super::bitreader_tests::parse(&bc);
        let module = root.find(BLOCK_MODULE).unwrap();
        let triple_rec = module.records_with(MODULE_CODE_TRIPLE);
        assert_eq!(triple_rec.len(), 1);
        assert_eq!(triple_rec[0].iter().map(|&x| x as u8).collect::<Vec<_>>(), shader::TRIPLE.as_bytes());
        let dl_rec = module.records_with(MODULE_CODE_DATALAYOUT);
        assert_eq!(dl_rec.len(), 1);
        assert_eq!(dl_rec[0].iter().map(|&x| x as u8).collect::<Vec<_>>(), shader::DATALAYOUT.as_bytes());
        let types = module.find(BLOCK_TYPE).unwrap();
        let sname_strings: Vec<String> = types
            .records_with(TYPE_CODE_STRUCT_NAME)
            .into_iter()
            .map(|r| String::from_utf8(r.iter().map(|&x| x as u8).collect()).unwrap())
            .collect();
        assert_eq!(sname_strings, ["dx.types.ResBind", "non-char6.type"]);
        let md = module.find(BLOCK_METADATA).unwrap();
        let md_strs: Vec<String> = md
            .records_with(METADATA_STRING)
            .into_iter()
            .map(|r| String::from_utf8(r.iter().map(|&x| x as u8).collect()).unwrap())
            .collect();
        assert_eq!(md_strs, ["SV_Position", "with-dash"]);
        let md_names: Vec<String> = md
            .records_with(METADATA_NAME)
            .into_iter()
            .map(|r| String::from_utf8(r.iter().map(|&x| x as u8).collect()).unwrap())
            .collect();
        assert_eq!(md_names, ["dx.entryPoints"]);
    }

    #[test]
    fn helper_and_entry_inherit_function_abbreviations() {
        let mut m = Module::new();
        m.define_entry("main");
        let a = m.f32c(1.5f32.to_bits());
        m.legacy_product(a, a);
        m.ret();
        let bc = m.try_to_bitcode(shader::TRIPLE, shader::DATALAYOUT).unwrap();
        let root = super::super::bitreader_tests::parse(&bc);
        let module = root.find(BLOCK_MODULE).unwrap();
        let info = module.find(BLOCK_BLOCKINFO).unwrap();
        assert_eq!(info.records_with(BLOCKINFO_CODE_SETBID), [&[BLOCK_FUNCTION as u64][..]]);
        let functions: Vec<_> = module.blocks.iter().filter(|b| b.id == BLOCK_FUNCTION).collect();
        assert_eq!(functions.len(), 2);
        assert_eq!(functions[0].records_with(FUNC_CODE_INST_CALL).len(), 1);
        assert_eq!(functions[1].records_with(FUNC_CODE_INST_CMP2).len(), 2);
    }

    #[test]
    fn compute_fmad_outlines_word_results_and_keeps_float_consumers() {
        use super::super::ops::Tertiary;
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let uav = s.raw_uav(0, 0);
        let zero = s.m.i32c(0);
        let values = s.raw_load(uav, zero, 3);
        let word = s.m.i32();
        let float = s.m.f32();
        let a = s.m.bitcast(values[0], float);
        let b = s.m.bitcast(values[1], float);
        for i in 0..5 {
            let c = s.m.f32c((i as f32 + 1.5).to_bits());
            let result = s.tertiary(Tertiary::FMad, a, b, c);
            let bits = s.m.bitcast(result, word);
            let addr = s.m.i32c(4 * i);
            s.raw_store(uav, addr, &[bits]);
            if i == 4 {
                let another = s.tertiary(Tertiary::FMad, result, b, c);
                let bits = s.m.bitcast(another, word);
                let addr = s.m.i32c(20);
                s.raw_store(uav, addr, &[bits]);
            }
        }
        let blob = s.try_finish([1, 1, 1], None).unwrap();
        validate::validate(&blob).unwrap();
        let dis = validate::disassemble(&blob).unwrap();
        assert_eq!(dis.matches("call i32 @xcl.fmad.words(").count(), 4);
        // Two entry calls retain float operands. The outlined function owns the third.
        assert_eq!(dis.matches("call float @dx.op.tertiary.f32(i32 46").count(), 3);
    }

    #[test]
    fn fmad_words_preserve_the_accumulator_and_intrinsic_opcode() {
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let uav = s.raw_uav(0, 0);
        let zero = s.m.i32c(0);
        let values = s.raw_load(uav, zero, 7);
        let float = s.m.f32();
        let [a, b, c] = [values[0], values[1], values[2]].map(|v| s.m.bitcast(v, float));
        let first = s.m.word_fmad(a, b, c);
        let second = s.m.word_fmad(b, c, first);
        let word = s.m.i32();
        let bits = s.m.bitcast(second, word);
        s.raw_store(uav, zero, &[bits]);
        let dxil = s.try_finish([1, 1, 1], None).unwrap();
        validate::validate(&dxil).unwrap();
        let dis = validate::disassemble(&dxil).unwrap();
        assert_eq!(dis.matches("call i32 @xcl.fmad.words(").count(), 2);
        let (_, body) = dis.split_once("define internal i32 @xcl.fmad.words(").unwrap();
        assert!(body.contains("bitcast i32 %2 to float"));
        assert_eq!(body.matches("call float @dx.op.tertiary.f32(i32 46, float %4, float %5, float %6)").count(), 1);
    }

    #[test]
    fn carried_window_preserves_the_high_zero_read_alias() {
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let mem = s.raw_uav(0, 0);
        let zero = s.m.i32c(0);
        let v = s.raw_load(mem, zero, 15);
        let word = s.m.i32();
        assert!(s.m.carried_read_window(v[2], v[3]).is_none());
        let carry = s.m.cmp(Pred::ULt, v[0], v[1]);
        let carry = s.m.cast(CastOp::ZExt, carry, word);
        let high = s.m.bin(BinOp::Add, v[2], carry);
        let win = s.m.carried_read_window(high, v[3]).unwrap();
        s.raw_store(mem, zero, &[win]);
        let dxil = s.try_finish([1, 1, 1], None).unwrap();
        validate::validate(&dxil).unwrap();
        let dis = validate::disassemble(&dxil).unwrap();
        let (_, body) = dis.split_once("define internal i32 @xcl.read.carry(").unwrap();
        assert!(body.contains("icmp ult i32 %0, %1"));
        assert!(body.contains("add i32 %2, %6"));
        assert!(body.contains("sub i32 %7, %3"));
        assert!(body.contains("icmp eq i32 %7, 0"));
        assert!(body.contains("select i1 %9, i32 0, i32 %8"));
    }

    #[test]
    fn legacy_products_share_one_zero_preserving_function() {
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let uav = s.raw_uav(0, 0);
        let offset = s.m.i32c(0);
        let values = s.raw_load(uav, offset, 7);
        let float = s.m.f32();
        let i32 = s.m.i32();
        let [a, b, c] = [values[0], values[1], values[2]].map(|v| s.m.cast(CastOp::BitCast, v, float));
        let ab = s.m.legacy_product(a, b);
        let abc = s.m.legacy_product(ab, c);
        let result = s.m.cast(CastOp::BitCast, abc, i32);
        s.raw_store(uav, offset, &[result]);
        let dxil = s.try_finish([1, 1, 1], None).unwrap();
        validate::validate(&dxil).unwrap();
        let dis = validate::disassemble(&dxil).unwrap();
        assert_eq!(dis.matches("call i32 @xcl.mul.legacy(").count(), 2);
        assert_eq!(dis.matches("define internal i32 @xcl.mul.legacy(").count(), 1);
        assert_eq!(dis.matches("fcmp oeq float").count(), 2);
        assert_eq!(dis.matches("fmul float").count(), 1);
        assert!(dis.contains("select i1") && dis.contains("float 0.000000e+00"));
    }

    #[test]
    fn pruned_direct_dxil_shader_with_live_table_and_dead_constants_validates() {
        let mut s = Shader::new(Stage::Compute, (6, 6));
        let (uav, i32) = (s.raw_uav(0, 0), s.m.i32());
        let (at, p_i32) = (s.m.array(4, i32), s.m.ptr(i32, 0));
        let vals = [s.m.i32c(10), s.m.i32c(20), s.m.i32c(30), s.m.i32c(40)];
        let init = s.m.aggregate(at, &vals); let tbl = s.m.global("live_tbl", at, 0, Some(init), true, 4);
        let tid = s.thread_id_in_group(0);
        let (c0, c2, c3) = (s.m.i32c(0), s.m.i32c(2), s.m.i32c(3));
        let idx = s.m.bin(BinOp::And, tid, c3); let ptr = s.m.gep(tbl, &[c0, idx]);
        let loaded = s.m.load(ptr, 4); let off = s.m.bin(BinOp::Shl, tid, c2);
        s.raw_store(uav, off, &[loaded]);
        for k in 0..64u32 { let _ = s.m.i32c(10_000 + k); }
        let d0 = s.m.i32c(9999); let g_dead = s.m.global("dead_inner_tbl", i32, 0, Some(d0), true, 4);
        let d_arr = s.m.array(1, p_i32); let _dead_agg = s.m.aggregate(d_arr, &[g_dead]);
        let dxil = s.try_finish([1, 1, 1], None).expect("try_finish must succeed");
        assert!(dxil.len() >= 32 && &dxil[..4] == b"DXBC");
        if crate::gpu::recomp::dxc::create_instance().is_some() {
            validate::validate(&dxil).expect("pruned DXIL shader must validate");
            let dis = validate::disassemble(&dxil).expect("disassemble pruned DXIL shader");
            assert!(dis.contains("@live_tbl") && !dis.contains("@dead_inner_tbl"), "unexpected globals:\n{dis}");
        }
    }
}
