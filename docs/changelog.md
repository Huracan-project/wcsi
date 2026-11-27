# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog], and this project adheres to
[Semantic Versioning].

## v2.2.1

### Added
-  Independent smoothing for the vorticity warm-core criterion.
-  CPS threshold bounds and signed-asymmetry support in `wcsi`.
-  Optional weak-system classification in `nature`.

### Fixed
- Prevented `nature` smoothing from joining different tracks.
- Corrected track endpoint indices in generated summaries.
- Added colour-map fallbacks and non-interactive plotting where required.

[Keep a Changelog]: https://keepachangelog.com/en/1.1.0/
[Semantic Versioning]: https://semver.org/spec/v2.0.0.html
