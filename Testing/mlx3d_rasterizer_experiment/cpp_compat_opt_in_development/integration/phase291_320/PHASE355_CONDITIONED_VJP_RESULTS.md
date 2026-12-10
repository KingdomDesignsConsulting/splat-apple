# Phase 355 conditioned mean-gradient diagnosis

The retained deterministic values from the Phase 349 failure match the world-mean y and z gradients at stable Gaussian ID 5051 byte for byte. The atomic route produced different values on this invocation. Its maximum difference from the deterministic route was 7.27e−6 across the five native training-gradient fields, within the original tolerance in this capture. The recorded Phase 349 failure remains in force.

| Training mean gradient | Atomic Phase 349 | Atomic Phase 355 | Deterministic, both captures |
| --- | ---: | ---: | ---: |
| y | −0.0038819741 | −0.0038907926 | −0.0038980623 |
| z | 0.0020594993 | 0.0020647983 | 0.0020688493 |

Native depth was 0.0118003, the covariance condition number was 86,725, and the determinant was 2.948e13. The determinant-floor fallback stayed inactive. The native list placed the witness in bottom-right tile 191. All 256 witness pixels were active. Both float64 compositor models agreed on every active interaction in that tile.

Both native routes agreed with the float64 projected-gradient reference when the reference started from the captured native projected values. Their world-mean gradients exceeded the same tolerance when the reference transported those projected derivatives through a smooth float64 projection. Maximum scaled errors were 2.96 and 3.75 under the actual loss and 27.70 and 21.80 under the fixed signed cotangent, for the atomic and deterministic routes respectively. This hybrid reference combines native raster inputs with a separate smooth projection differential. The fully float64 reference also exceeded signed mean-gradient tolerance on both routes. The deterministic direct scale and quaternion derivatives were byte-identical to their world gradients. Both finite-difference step sizes agreed within the refinement bounds.

Transporting each actual native projected gradient through the same float64 projection differential yielded cross-route mean spreads of 3.84e−7 under the training loss and 5.53e−4 under the signed cotangent. The measured native spreads were 7.27e−6 and 8.10e−3. This localizes sensitivity to the projection reverse pass and the interaction with its projected inputs. A derivative-only study can isolate its arithmetic while preserving the existing forward image and tile/depth keys. Phase 355 produces no timing or sorting decision.

The worker entered under two zero-percent GPU readings and retained the shared lease through completion. It opened one authenticated training image. The private original report and native capture hashes are in the readback. Source tree ac572c3c0a0f12ae4ea3eb9866f69e74df7e139b was published in GitHub commit 81fb4e5f784de1d5f9517f2d154d4956c8584804.

[Contract and reproduction](PHASE355_CONDITIONED_VJP_CONTRACT.md) · [Native and independent FP64 readback](phase355_conditioned_vjp_readback.json)
