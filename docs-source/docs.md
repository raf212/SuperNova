# Core storage terminology

[Home](../readme.md) · [Core build guide](../core/readme.md)

## **SuperNova Terminology**
| Term                           | Meaning in SuperNova                                                                      |
| ------------------------------ | ----------------------------------------------------------------------------------------- |
| **SuperNova**                  | The complete computational runtime                                                        |
| **Adaptive Packed Cell (APC)** | Schema-typed numerical storage associated with a lifecycle-qualified identity             |
| **Fabric**                     | Relocatable backing storage and coordinated topology infrastructure                       |
| **ModelIR**                    | Persistent mathematical model description and physical-state bindings                     |
| **Dense block**                | A structural unit grouping logical nodes and their physical carriers                      |
| **Computational graph**        | Dependencies between mathematical operations                                              |
| **Generative graph**           | Probabilistic relationships between modeled variables                                     |
| **Structural mutation**        | A validated change to active computational structure                                      |
| **Structural learning**        | An algorithm that decides which structural changes to propose                             |
| **Parameter learning**         | Numerical parameter updates under a learning rule                                         |
| **Inference**                  | Computation of outputs, latent states or posterior beliefs                                |
| **Structure revision**         | Identity of a coherently published structural configuration                               |
| **Execution plan**             | Derived schedule, numerical geometry and execution descriptors                            |
| **Compilation**                | Translation of a representation into an executable form                                   |
| **JIT compilation**            | Compilation performed at runtime                                                          |
| **Specialization**             | Adaptation of executable code or an execution artifact to particular assumptions          |
| **Heterogeneous execution**    | Execution through supported different device/backend configurations                       |
| **Model agnosticism**          | Infrastructure does not prescribe one mathematical model family                           |
| **Learning-rule agnosticism**  | Compatible learning procedures can be selected independently of persistent model identity |

See the [APC API](../core/headers/AdaptivePackedCellContainer/AdaptivePackedCellContainer.hpp), [region schema](../core/headers/AdaptivePackedCellContainer/APCOrchestrators/SchemaOrchestratorForRegion.hpp), and [column definitions](../core/headers/AdaptivePackedCellContainer/APCOrchestrators/SharedConf.hpp) for the current C++ types.
