> 01. Remove unnecessery friend class dependencies wher public facing classes can expose unnecessey privete functions to each others.

> 02. GHGFModel.cpp -> InitializeGHGFFabric : Is a place holder and AI generated used temporaryly before writing global model builder.

> 03. RegionSchemaRecord : unnecessery values can be removed and resolve should GHGF directly use RegionSchemaRecord ??

> 04. Properly reconfigure GHGF -> it can support its own model and can also work as learning algorithm.

> 05. We only support cuda auto discovery in wsl and windows. In future if we can test in Rcom, Intel, metal we can fix based on it.

> 010. Fix CODE:: BTA001

**RESULT**
[AdaptiveCpp](https://github.com/raf212/AdaptiveCpp/tree/develop) - passed for windows and linux passed
