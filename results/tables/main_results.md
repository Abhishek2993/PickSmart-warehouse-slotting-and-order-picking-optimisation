| Routing     | Batching               | Slotting                                  |   Distance / order (m) |   Pick time / order (s) | vs random   | vs department   |
|:------------|:-----------------------|:------------------------------------------|-----------------------:|------------------------:|:------------|:----------------|
| S-shape     | Single order           | Random (5-seed mean)                      |                  430   |                     502 | -           | +14.7%          |
| S-shape     | Single order           | Department (store-like)                   |                  375   |                     447 | -12.8%      | -               |
| S-shape     | Single order           | COI / ABC                                 |                  347.5 |                     420 | -19.2%      | -7.3%           |
| S-shape     | Single order           | Ablation: frequency by aisle, no affinity |                  312.9 |                     385 | -27.2%      | -16.6%          |
| S-shape     | Single order           | Affinity clusters                         |                  310.3 |                     382 | -27.8%      | -17.3%          |
| S-shape     | Seed batching          | Random (5-seed mean)                      |                  275.6 |                     348 | -           | +14.9%          |
| S-shape     | Seed batching          | Department (store-like)                   |                  239.8 |                     312 | -13.0%      | -               |
| S-shape     | Seed batching          | COI / ABC                                 |                  226.7 |                     299 | -17.7%      | -5.5%           |
| S-shape     | Seed batching          | Ablation: frequency by aisle, no affinity |                  201.7 |                     274 | -26.8%      | -15.9%          |
| S-shape     | Seed batching          | Affinity clusters                         |                  201.2 |                     273 | -27.0%      | -16.1%          |
| S-shape     | Clarke-Wright batching | Random (5-seed mean)                      |                  269.5 |                     342 | -           | +16.1%          |
| S-shape     | Clarke-Wright batching | Department (store-like)                   |                  232.2 |                     304 | -13.8%      | -               |
| S-shape     | Clarke-Wright batching | COI / ABC                                 |                  218.5 |                     291 | -18.9%      | -5.9%           |
| S-shape     | Clarke-Wright batching | Ablation: frequency by aisle, no affinity |                  193.1 |                     265 | -28.3%      | -16.8%          |
| S-shape     | Clarke-Wright batching | Affinity clusters                         |                  192.4 |                     265 | -28.6%      | -17.1%          |
| Largest gap | Single order           | Random (5-seed mean)                      |                  357.5 |                     430 | -           | +11.1%          |
| Largest gap | Single order           | Department (store-like)                   |                  321.8 |                     394 | -10.0%      | -               |
| Largest gap | Single order           | COI / ABC                                 |                  280.6 |                     353 | -21.5%      | -12.8%          |
| Largest gap | Single order           | Ablation: frequency by aisle, no affinity |                  274.8 |                     347 | -23.1%      | -14.6%          |
| Largest gap | Single order           | Affinity clusters                         |                  266.6 |                     339 | -25.4%      | -17.2%          |
| Largest gap | Seed batching          | Random (5-seed mean)                      |                  228.3 |                     300 | -           | +10.7%          |
| Largest gap | Seed batching          | Department (store-like)                   |                  206.2 |                     278 | -9.6%       | -               |
| Largest gap | Seed batching          | COI / ABC                                 |                  181.9 |                     254 | -20.3%      | -11.8%          |
| Largest gap | Seed batching          | Ablation: frequency by aisle, no affinity |                  181.9 |                     254 | -20.3%      | -11.8%          |
| Largest gap | Seed batching          | Affinity clusters                         |                  174.8 |                     247 | -23.4%      | -15.2%          |
| Largest gap | Clarke-Wright batching | Random (5-seed mean)                      |                  216.1 |                     288 | -           | +11.4%          |
| Largest gap | Clarke-Wright batching | Department (store-like)                   |                  193.9 |                     266 | -10.3%      | -               |
| Largest gap | Clarke-Wright batching | COI / ABC                                 |                  168.4 |                     241 | -22.1%      | -13.2%          |
| Largest gap | Clarke-Wright batching | Ablation: frequency by aisle, no affinity |                  167.5 |                     240 | -22.5%      | -13.6%          |
| Largest gap | Clarke-Wright batching | Affinity clusters                         |                  161   |                     233 | -25.5%      | -17.0%          |
