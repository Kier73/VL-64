# VL-64 interface and compatibility contracts

## Package identity

| Surface | Contract |
|---|---|
| Distribution name | `virtual-layer-dynamics-64` |
| Canonical Python namespace | `vld64` |
| Current package version | `0.7.0` |
| Public API contract identifier | `vld64.api.v1` |
| Legacy compatibility namespace | `vld` |
| Core size boundary | `src/vld64/` only; adapters, experiments, tests, and the legacy shim are outside the measured core |

The distribution name and import namespace are deliberately distinct. Consumers
install `virtual-layer-dynamics-64` and import `vld64`.

## Public API rule

The root-level `vld64.__all__` is the supported import surface for cross-repository
consumers. It is the contract-tested list of exported names. Internal module paths
may be reorganized and are not an interoperability guarantee.

Current root exports include the following capability families:

- Ground and observation: `ObservedGround`, `ObserverIntention`, `GroundRegistry`.
- Intention and effects: `IntentionSpec`, `IntentionCompiler`, `EffectLedger`,
  `QuorumAuthority`, `AutopoieticDiscoveryLoop`.
- Byte and I/O substrates: `ByteLens`, `PageSpace`, `GitWireV2Parser`,
  `HeadlessOS`, `SafetensorsGlance`, `StreamPathMachine`.
- Algebra and verification: `affine_navigate`, `domain_digest`,
  `ExactFieldMatrix`, `HashChainedJournal`, `ScopedVectorClock`, `EGraph`.

Use only names actually present in `vld64.__all__`; this document is descriptive,
while the installed package and its conformance test are authoritative.

## Compatibility policy

- `vld64` is canonical for all new code, experiments, and workflows.
- `vld` is a migration adapter for root-level public exports and `python -m vld`.
- The adapter does **not** promise legacy submodule imports such as
  `vld.micro_kernel`. Replace those with root imports from `vld64` or documented
  `vld64.*` modules.
- The compatibility adapter remains outside the 64 KiB source measurement.
- Package version and API contract version are separate. Additive root exports may
  remain within `vld64.api.v1`; a breaking root-API change requires a new API
  contract identifier and a migration note. While the package remains pre-1.0,
  breaking package changes also require an explicit minor-version change.
- Serialized evidence and report formats must carry their own schema identifiers;
  consumers must not infer a data-schema version from the package version.

## Cross-repository consumption

E-CPU, FileVisor, Structural Vision, Intelligent Emulation, and In-Formation-Space
should depend on the documented root exports rather than importing private
implementation paths. An adapter crossing a repository boundary must pin the
package version or commit and record:

1. the API contract identifier;
2. the producer and consumer repository revisions;
3. the input/evidence schema identifier and digest;
4. the operation or intention identifier;
5. the result receipt and any recovery/checkpoint reference.

A successful import or type check is not proof that a remote operation succeeded.
Execution receipts, source identity, and recovery state remain separately verified.

## Conformance checks

The test suite verifies that:

- installed distribution metadata equals `vld64.__version__`;
- `vld` and `vld64` expose the same root API contract and objects;
- every name in `vld64.__all__` exists;
- both `python -m vld --help` and `python -m vld64 --help` work;
- package discovery includes both the canonical package and the compatibility shim.

The compressive Ground workflow runs these checks on its supported Python matrix.
