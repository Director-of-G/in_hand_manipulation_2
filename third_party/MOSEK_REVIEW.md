# MOSEK distribution review — 2026-11-14

The archived library is `opt/drake/lib/libmosek64.so.10.0`, SHA256
`0979c6a3f6c8c992ea504b1b496e2fb34c26a9915458d68ed9af984c72a8f714`.
The matching local Drake source fixes MOSEK 10.0.46. No activation key is included.

Materials preserved in `licenses/mosek/`:

- The EULA supplied with this binary distribution.
- Drake's MOSEK redistribution agreement, dated 2022.
- MOSEK's bundled third-party notices.

These files already existed in the captured Drake installation. They have now
also been made visible in this repository; copying them does not create a new
permission to redistribute the library.

## Official sources examined

- [Drake BSD-3-Clause license](https://github.com/RobotLocomotion/drake/blob/master/LICENSE.TXT)
  permits redistribution of Drake subject to its notice requirements. It does
  not replace separately licensed proprietary dependencies' terms.
- [Drake's MOSEK agreement](https://github.com/RobotLocomotion/drake/blob/master/tools/workspace/mosek/drake_mosek_redistribution.txt)
  matches the archived text byte-for-byte. Clauses 5.1 and 9 cover embedding and
  licenses for distributors, with MIT CSAIL as the named licensee. We have not
  established that this project holds such a distribution license.
- [MOSEK's current EULA](https://docs.mosek.com/license/license.pdf), linked from
  its [official license page](https://www.mosek.com/products/license-agreement/),
  is dated 2023-04-27. Clauses 6.2 and 10 restrict sublicensing and copying unless
  separately permitted. The older bundled EULA contains the same relevant
  restrictions; it is retained rather than silently replaced.
- The [official deployment guide](https://docs.mosek.com/latest/capi/guidelines-optimizer.html#deployment)
  describes shared libraries needed when redistributing applications. This is
  useful technical guidance but does not resolve which authorization applies to
  our particular distribution.

## Result and selected delivery mechanism

The review has not established permission for this project's public redistribution
of MOSEK. This is an unresolved authorization question, not a claim that MOSEK can
never be redistributed. The maintainer selected vendor-direct first-use download
instead of including MOSEK in the release archive or image.

Two possible resolutions are a written clarification from MOSEK/Drake covering
this distribution, or a package/image which omits the proprietary library and
obtains the fixed library directly from MOSEK on the user's machine. Downloading
MOSEK during an image build still embeds it in the distributed image and does not
resolve this question. A runtime download would need a checksum, cache and an
explicit first-run network requirement; it would not require rebuilding C++.

`scripts/mosek.json` fixes the vendor archive and library checksums for 10.0.46.
The original captured library reports that same version through `MSK_getversion`,
but its file hash differs from the vendor library (its RPATH was adjusted during
Drake installation). Compatibility with the unmodified vendor file must therefore
be validated, not inferred from the version number alone.
