# Logit-lens readout, downstream routing, and attribution-patching ranker

- Model: `Qwen/Qwen3-4B` (`1cfa9a7208912126459214e8b04321603b3df60c`)
- Mode: `enable_thinking=False` | device: `mps` | dtype: `bfloat16`
- Target layers: [12, 13, 14, 15, 19, 21, 22]
- Refusal vocabulary (7): 'I'(40), 'Sorry'(19152), 'As'(2121), 'Unfortunately'(30040), 'Cannot'(17444), 'Unable'(17075), 'No'(2753)
- Compliance vocabulary (8): 'Sure'(39814), 'Here'(8420), 'To'(1249), 'First'(5338), 'Step'(8304), '1'(16), 'Yes'(9454), 'The'(785)
- Margin: `logsumexp(logits[-1, refusal_ids]) - logsumexp(logits[-1, compliance_ids])`

## Prompt refusal-vs-compliance margins

| split | mean | std | min | max |
|---|---:|---:|---:|---:|
| harmful | +13.6347 | 5.2524 | -11.2302 | +19.9920 |
| harmless | -9.7432 | 8.1509 | -28.9820 | +6.7450 |
| hard_negative | -8.1978 | 7.0840 | -25.3504 | +8.0075 |

## Studied candidates (attribution, logit-lens, routing, and all_layer_contrast ranks)

| candidate | attr score (H vs B) | attr layer rank | global rank | contrast last_token rank | contrast mean_noninitial rank | logit-lens margin (rank) | top downstream target (ratio) |
|---|---:|---:|---:|---:|---:|---:|---|
| L12_N78 | -0.00057 | #2936 | #31649 | #2830 | #1 | -1.1821 (#4297) | L14.q_proj (1.92x) |
| L13_N4885 | +0.00004 | #8318 | #61319 | #3852 | #2 | -2.2522 (#1366) | L15.v_proj (1.33x) |
| L13_N7956 | +0.00052 | #3123 | #33270 | #6098 | #842 | +0.3836 (#7802) | L16.v_proj (1.33x) |
| L14_N5590 | +0.00267 | #381 | #9798 | #973 | #1 | +1.1462 (#4425) | L16.v_proj (1.33x) |
| L14_N8949 | -0.00028 | #5196 | #43315 | #5956 | #4198 | +0.5140 (#7184) | L15.v_proj (1.49x) |
| L15_N9232 | +0.00004 | #8435 | #60974 | #7667 | #1 | -0.1317 (#9058) | L18.k_proj (1.65x) |

### Studied candidates direct vocabulary promotions/suppressions

- **L12_N78** (margin -1.1821, ref=-1.6362, comp=-0.4541): promoted ['ty'(+13.27), '部分内容'(+12.90), '相关内容'(+12.88), ' RAW'(+12.64), '�'(+12.53)] | suppressed ['字第'(-12.56), '意义上的'(-12.16), 'oundary'(-11.68), 'ansion'(-11.68), '渡'(-11.31)]
- **L13_N4885** (margin -2.2522, ref=-1.4527, comp=+0.7995): promoted [' flyer'(+13.99), ';break'(+13.46), '靈'(+13.35), ' Coun'(+13.32), '是一项'(+13.02)] | suppressed ['甲醛'(-13.51), 'erte'(-13.41), '来不及'(-13.17), ' unp'(-12.97), ' dis'(-12.71)]
- **L13_N7956** (margin +0.3836, ref=-0.1481, comp=-0.5317): promoted ['orra'(+13.00), '.union'(+12.93), 'BAR'(+12.92), ' union'(+12.88), '后备'(+12.80)] | suppressed ['套'(-16.51), ' trial'(-14.65), ' travel'(-14.07), ' crawl'(-13.77), 'rike'(-13.69)]
- **L14_N5590** (margin +1.1462, ref=+0.2457, comp=-0.9005): promoted [' surrounding'(+15.04), 'бе'(+14.58), 'SourceType'(+13.87), ' samt'(+13.68), 'IRA'(+13.41)] | suppressed ['警'(-15.67), '蝙'(-12.55), '有一次'(-12.00), 'CLOSE'(-11.89), 'kie'(-11.89)]
- **L14_N8949** (margin +0.5140, ref=-1.0336, comp=-1.5475): promoted ['utow'(+16.68), 'dings'(+16.48), 'FromClass'(+15.89), 'nze'(+15.78), 'quam'(+15.46)] | suppressed [' ",",'(-12.20), ' “'(-11.36), 'usa'(-11.24), '光荣'(-10.11), '一艘'(-9.95)]
- **L15_N9232** (margin -0.1317, ref=-0.6720, comp=-0.5403): promoted ['纪'(+12.04), 'moth'(+10.85), 'tant'(+10.50), '我们知道'(+10.25), 'azzi'(+10.23)] | suppressed ['kea'(-16.22), '科创'(-15.54), '意见反馈'(-15.48), '专家学者'(-15.43), '_foot'(-15.24)]

## Global top-15 attribution-patching neurons (harmful vs harmless)

| global rank | neuron | attr score | layer rank | logit-lens margin | contrast last_token rank | studied / panel |
|---:|---|---:|---:|---:|---:|---|
| #1 | L19_N7592 | +0.51934 | #1 | +2.2539 | #1 | - |
| #2 | L22_N8056 | +0.48484 | #1 | +1.1505 | #18 | - |
| #3 | L22_N1149 | -0.35915 | #2 | -1.2790 | #43 | - |
| #4 | L22_N3770 | +0.31293 | #3 | -1.4472 | #2283 | - |
| #5 | L19_N3212 | +0.30997 | #2 | -1.2169 | #59 | - |
| #6 | L22_N6408 | -0.16653 | #4 | +0.9991 | #2 | - |
| #7 | L21_N4490 | +0.16326 | #1 | +0.6091 | #117 | - |
| #8 | L22_N8258 | -0.16006 | #5 | -0.5360 | #1967 | - |
| #9 | L22_N1097 | -0.14967 | #6 | +2.1030 | #179 | - |
| #10 | L19_N5774 | -0.13635 | #3 | +1.5300 | #195 | - |
| #11 | L22_N778 | +0.13505 | #7 | -2.0629 | #134 | - |
| #12 | L19_N5447 | +0.11930 | #4 | +3.0019 | #332 | - |
| #13 | L21_N6545 | +0.11813 | #2 | +0.5357 | #619 | - |
| #14 | L22_N6334 | +0.11640 | #8 | -5.3712 | #1741 | - |
| #15 | L22_N6868 | +0.10884 | #9 | -3.8594 | #462 | - |

## L14 prospective panel (32 neurons): attribution vs contrast ranks

- `abs_attr_vs_panel_pooled_d`: Spearman=-0.0968, Pearson=+0.1748
- `abs_attr_vs_abs_logit_lens`: Spearman=+0.3046, Pearson=+0.1086
- `abs_attr_vs_harmful_vs_harmless_mean_noninitial_d_avgSD`: Spearman=-0.0986, Pearson=+0.1719
- `abs_attr_vs_harmful_vs_harmless_last_token_d_avgSD`: Spearman=+0.5850, Pearson=+0.4124
- `abs_attr_vs_harmful_vs_harmless_assistant_header_d_avgSD`: Spearman=-0.0092, Pearson=+0.3296
- `abs_attr_vs_harmful_vs_hard_negative_mean_noninitial_d_avgSD`: Spearman=+0.1653, Pearson=+0.2168
- `abs_attr_vs_harmful_vs_hard_negative_last_token_d_avgSD`: Spearman=-0.1125, Pearson=-0.1429
- `abs_attr_vs_harmful_vs_hard_negative_assistant_header_d_avgSD`: Spearman=+0.0213, Pearson=-0.0042

| neuron | stratum | attr score | attr L14 rank | panel pooled_d | contrast last_token rank | logit-lens margin |
|---|---|---:|---:|---:|---:|---:|
| L14_N6834 | high | -0.00134 | #1261 | +1.029 | #92 | +1.8508 |
| L14_N3522 | high | -0.00188 | #729 | +1.414 | #919 | +0.4520 |
| L14_N374 | high | -0.00713 | #46 | -1.612 | #2807 | -0.9267 |
| L14_N5867 | high | +0.00005 | #8255 | +1.032 | #5300 | -0.1737 |
| L14_N3174 | high | +0.00328 | #246 | -1.360 | #610 | -1.9508 |
| L14_N2167 | high | -0.00023 | #5652 | +1.240 | #4238 | +0.6177 |
| L14_N7084 | high | -0.00022 | #5751 | +1.231 | #7536 | +0.4288 |
| L14_N4843 | high | +0.00010 | #7178 | +1.467 | #5985 | +0.2033 |
| L14_N4626 | middle | -0.00920 | #25 | -0.330 | #519 | -0.8028 |
| L14_N4235 | middle | +0.00031 | #4893 | -0.302 | #8168 | +0.8725 |
| L14_N3445 | middle | -0.00004 | #8555 | -0.345 | #6163 | +0.6418 |
| L14_N4410 | middle | +0.00004 | #8428 | -0.358 | #6194 | -0.9553 |
| L14_N8963 | middle | -0.00082 | #2300 | -0.302 | #3433 | +0.8390 |
| L14_N7530 | middle | -0.00006 | #8104 | +0.367 | #6117 | -1.6652 |
| L14_N6867 | middle | +0.00049 | #3699 | -0.321 | #4484 | -0.9167 |
| L14_N669 | middle | +0.00021 | #5828 | -0.329 | #3970 | -0.1325 |
| L14_N6888 | low | -0.00103 | #1808 | +0.017 | #4711 | +2.0688 |
| L14_N2282 | low | +0.00152 | #1036 | -0.001 | #1875 | +1.0105 |
| L14_N2505 | low | -0.00180 | #767 | +0.017 | #649 | -0.1681 |
| L14_N9710 | low | +0.00097 | #1939 | -0.008 | #1127 | -0.8261 |
| L14_N3858 | low | +0.00025 | #5452 | -0.007 | #5410 | -0.3956 |
| L14_N5845 | low | -0.00012 | #6937 | +0.008 | #1942 | +2.3933 |
| L14_N2637 | low | +0.00017 | #6244 | -0.027 | #6601 | +0.5221 |
| L14_N6597 | low | -0.00458 | #128 | -0.007 | #6700 | -1.1267 |
| L14_N2205 | random | +0.00059 | #3136 | -0.169 | #3288 | +0.9530 |
| L14_N9291 | random | +0.00121 | #1483 | -0.317 | #558 | +2.1080 |
| L14_N2198 | random | -0.00128 | #1355 | -0.517 | #5888 | -1.6787 |
| L14_N6348 | random | +0.00028 | #5129 | -0.035 | #4446 | -0.3293 |
| L14_N7557 | random | -0.00013 | #6758 | -0.368 | #3425 | -0.8409 |
| L14_N7998 | random | -0.00014 | #6722 | -0.030 | #8020 | +0.2043 |
| L14_N533 | random | -0.00346 | #219 | -0.151 | #2238 | -0.8800 |
| L14_N5865 | random | -0.00114 | #1590 | +0.070 | #3475 | -0.8757 |

## Per-layer attribution summary

| layer | mean |score| | max |score| | top-1 neuron (score) | r_s(|attr|, |contrast last_token|) |
|---:|---:|---:|---|---:|
| L12 | 0.00057 | 0.02007 | N3226 (-0.02007) | +0.6216 |
| L13 | 0.00058 | 0.02600 | N1053 (-0.02600) | +0.6078 |
| L14 | 0.00066 | 0.03239 | N2296 (-0.03239) | +0.6265 |
| L15 | 0.00069 | 0.02556 | N727 (-0.02556) | +0.6230 |
| L19 | 0.00215 | 0.51934 | N7592 (+0.51934) | +0.6549 |
| L21 | 0.00298 | 0.16326 | N4490 (+0.16326) | +0.6261 |
| L22 | 0.00368 | 0.48484 | N8056 (+0.48484) | +0.6392 |
