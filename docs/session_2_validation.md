# Arabic CX Analyzer | Session 2 validation

**Decision.** Use Epoch 1 of CAMeLBERT-DA for the local sentiment prototype. On 1,195 held-out validation tweets it classified 918 correctly, 77 more than balanced logistic regression. The final test set stays reserved. The results apply to these tweets. Contact-centre performance is unknown.

| Validation group | Rows | Balanced LR macro-F1 | Tuned macro-F1 | Reference macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1,195 | 67.27% | 74.38% | 68.41% |
| Egyptian | 262 | 65.92% | 70.46% | 71.11% |
| Sarcastic | 192 | 43.55% | 45.90% | 44.78% |

### What changed

The tuned model correctly classified 141 more neutral, 11 fewer negative and 36 fewer positive examples than the reference model. These changes yield a net gain of 94. For a complaint queue, compare negative recall (79.35% tuned versus 82.09% reference) and the cost of missed complaints. The reference model led on Egyptian macro-F1. It classified two extra Egyptian tweets correctly. Its training datasets include ASTD and SemEval, which also contributed to ArSarcasm. Exact tweet overlap remains unknown.

### Training

The manual PyTorch loop used AdamW at 0.00002, linear warmup (127 steps), FP16, gradient clipping at 1.0 and dynamic padding in batches of 16. The longest training message used 63 tokens including special tokens. The 64-token cap retained every training example. Training loss fell from 0.7457 to 0.4608 while validation loss rose from 0.5852 to 0.6185. Validation macro-F1 fell from 74.38% to 74.20%. Patience of one stopped training after Epoch 2. The chosen checkpoint is epoch_1.

### Remaining evidence

The tuned classifier made 277 errors. In 244 cases either the label or the prediction was neutral. Both Transformers missed 178 tweets. Full manual review of 20 errors is pending. The NER prototype combines CAMeLBERT and phone/order rules. Human annotation and exact-span evaluation for the 50 synthetic messages are pending. No NER quality score is claimed. The intent pipeline also uses synthetic data and got only 4 of 10 fresh phrasings right.

### Interview practice

**Why keep the reference model in the report?** It identified a trade-off in negative recall and provided a second view on dialect performance. Possible training overlap limits conclusions about generalization.

**Does a high score mean the response is safe to automate?** The probabilities are uncalibrated. I would check calibration and measure missed complaints at candidate operating thresholds on representative customer messages before selecting an automation policy.
