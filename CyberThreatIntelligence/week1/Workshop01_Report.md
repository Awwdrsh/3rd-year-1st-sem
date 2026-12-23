## 7. Task 3 – Report (max. 500 words)

**Experimental set‑up.** The Kaggle SMS Spam Collection (5,169 unique messages, 12.6 % spam) was used for training and the 100 messages in `spamtest.txt` (16 spam, 84 ham) for testing. Every test message also exists in the Kaggle file, so those messages were removed from training; without this control all models scored 100 % by memorisation. Spam is the positive class: precision is the share of blocked messages that really are spam, recall the share of spam that is caught.

**Baseline.** The workshop's NLTK Naive Bayes, a Bayesian filter in the tradition of Sahami et al. (1998), turns every lower‑cased token into one of 12,929 boolean features. It achieved precision 1.00 but recall 0.56, delivering 7 of 16 spam. The words present in these misses were spam‑like ("urgent!", "prize", "awarded"), yet P(spam) stayed below 0.15. The cause is the representation: a multivariate Bernoulli model also scores the thousands of *absent* words, and the absence of every other spam‑typical word, combined with the 87 % ham prior, outweighs a handful of present ones. Phone numbers, prices ("£2000") and URLs are out‑of‑vocabulary tokens, so the strongest spam cues contribute nothing. Metsis, Androutsopoulos and Paliouras (2006) report exactly this weakness of Bernoulli relative to multinomial NB.

**Feature‑engineering schemes.** Removing punctuation and stop‑words, stemming and TF‑IDF weighting (S2) lifted Multinomial NB recall from 0.56 to 0.94 with precision still 1.00, leaving one miss: "Are you unique enough? … www.areyouunique.co.uk", whose only clue is a URL. TF‑IDF's L2 normalisation also rescued the sigmoid SVM, which collapsed to F1 0.16 on raw counts (S1) because unscaled count vectors saturate the kernel. Bigrams (S3) left the test result unchanged but raised NB hold‑out F1 (0.91 → 0.93). Adding four shape features (length, digit density, capitalisation, phone/URL flag) in S4 was the only scheme to catch the URL‑only spam, giving recall 1.00 for NB and Logistic Regression, but it introduced one false positive: a ham message containing an e‑mail address. Features describing how spam *looks* therefore raise recall but admit unusual ham.

**Classifier comparison.** Multinomial NB was best or joint‑best in every scheme (F1 0.97–1.00) and the fastest to train, consistent with Almeida, Gómez Hidalgo and Yamakami (2011), who found simple linear models strongest on this corpus. Logistic Regression matched it; both suit sparse, high‑dimensional word vectors. Decision Trees were weakest (F1 0.80–0.91), as greedy splits on single words overfit. The sigmoid SVM was scaling‑dependent; a linear kernel would be preferable. Raw counts with NB/LR scored perfectly on the 100 test messages but lower on the 1,520‑message hold‑out (F1 0.91/0.90) than stemmed TF‑IDF, so the small test set must be read cautiously.

**Conclusion.** S4 Multinomial NB (recall 1.00, precision 0.94, hold‑out F1 0.94) is the best filter overall; where false positives are unacceptable, S2 Multinomial NB (precision 1.00, recall 0.94) is the safer choice.

### References

Almeida, T.A., Gómez Hidalgo, J.M. and Yamakami, A. (2011) 'Contributions to the study of SMS spam filtering: new collection and results', *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11)*. Mountain View, CA, 19–22 September. New York: ACM, pp. 259–262.

Metsis, V., Androutsopoulos, I. and Paliouras, G. (2006) 'Spam filtering with Naive Bayes – which Naive Bayes?', *Third Conference on Email and Anti‑Spam (CEAS 2006)*. Mountain View, CA, 27–28 July.

Sahami, M., Dumais, S., Heckerman, D. and Horvitz, E. (1998) 'A Bayesian approach to filtering junk e‑mail', *Learning for Text Categorization: Papers from the 1998 AAAI Workshop*. Madison, WI. Technical Report WS‑98‑05. Menlo Park, CA: AAAI Press, pp. 55–62.

UCI Machine Learning (2016) *SMS Spam Collection Dataset*, version 1 [Dataset]. Kaggle. Available at: https://www.kaggle.com/uciml/sms-spam-collection-dataset/version/1 (Accessed: 8 October 2026).
