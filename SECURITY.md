# Security (`MatyEjsr/xcl-ultimate`)

## Supported Versions

Only `main` in [`MatyEjsr/xcl-ultimate`](https://github.com/MatyEjsr/xcl-ultimate) is maintained. Fixes land on `main` as verified.

## Reporting a Vulnerability

Please do not open a public issue for a security vulnerability. Report it privately using GitHub Security Advisories:

- <https://github.com/MatyEjsr/xcl-ultimate/security/advisories/new>

Include a concise description, reproduction steps, and the commit hash you tested. Never attach unpacked game files, memory dumps, keys, or personal paths.

Normal runtime bugs, shader issues, or GPU stability reports belong on [GitHub Issues](https://github.com/MatyEjsr/xcl-ultimate/issues).

## Scope & Trust Model

XCL runs unpacked title binaries with your standard Windows user privileges; it is not a sandbox. Security-relevant reports include:

- writes escaping the VFS overlay into the read-only game folder or outside the configured `XCL_DATA_ROOT`
- console path traversal (`GAME:`, `G:`, `S:\`, `T:\`, etc.) resolving outside intended roots
- crafted shader containers, RPF archives, or PE inputs causing memory corruption in `xcl.exe`
- accidental leakage of sensitive local paths or credentials in `report.json` or logs

## No Warranty

`xcl-ultimate` is licensed under **GPL-3.0-or-later** and comes with no warranty (see [`LICENSE`](LICENSE)).
