# Design evidence (training set only)

Post-hoc diagnostics on the 60,000 official training images; they did not select thresholds or edges.

Central 20 x 20 ink share: mean 96.54%, minimum 78.19%.

| Density quantile | 10% | 25% | 50% | 75% | 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Value | 0.000 | 0.047 | 0.235 | 0.409 | 0.553 |

| State | 0 | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Share | 25.5% | 13.3% | 20.5% | 26.2% | 14.5% |

| Adjacent pair | Direction | I(Fa; Fb given Y), nats | Mixed | Horizontal |
| --- | --- | ---: | :---: | :---: |
| F3-F6 | vertical | 0.1533 | yes |  |
| F9-F12 | vertical | 0.1452 | yes |  |
| F1-F4 | vertical | 0.1212 | yes |  |
| F11-F12 | horizontal | 0.0963 |  | yes |
| F2-F3 | horizontal | 0.0759 | yes | yes |
| F7-F10 | vertical | 0.0753 | yes |  |
| F4-F5 | horizontal | 0.0699 | yes | yes |
| F6-F9 | vertical | 0.0688 |  |  |
| F4-F7 | vertical | 0.0670 |  |  |
| F5-F8 | vertical | 0.0631 |  |  |
| F1-F2 | horizontal | 0.0622 |  | yes |
| F10-F11 | horizontal | 0.0583 | yes | yes |
| F2-F5 | vertical | 0.0583 |  |  |
| F8-F11 | vertical | 0.0574 |  |  |
| F8-F9 | horizontal | 0.0567 | yes | yes |
| F5-F6 | horizontal | 0.0540 |  | yes |
| F7-F8 | horizontal | 0.0284 |  | yes |

Sum over the 8 feature edges: mixed 0.7558, horizontal 0.5016.
