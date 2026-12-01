# Core storage terminology

[Home](../readme.md) · [Core build guide](../core/readme.md)

| Term | Meaning in the current core |
| --- | --- |
| APC | An Adaptive Packed Cell Container groups numerical storage regions and exposes APC-level operations for relationships to parent APCs. |
| MacroColumn | A named region of an APC. The current `MacroColumnOfAPC` enum defines ten slots, including weight, bias, state and error. The region schema describes the stored elements. |
| Node | A logical model element with numerical state and relationships. For example, a numerical region can hold multiple logical elements. The APC API manages parent relationships at the container level. |
| Fabric | The shared runtime storage and coordination layer that owns APC handles and manages their lifetime and relationships. |

See the [APC API](../core/headers/AdaptivePackedCellContainer/AdaptivePackedCellContainer.hpp), [region schema](../core/headers/AdaptivePackedCellContainer/APCOrchestrators/SchemaOrchestratorForRegion.hpp), and [column definitions](../core/headers/AdaptivePackedCellContainer/APCOrchestrators/SharedConf.hpp) for the current C++ types.
