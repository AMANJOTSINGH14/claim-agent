# Evaluation: sw-20261120-232219-4ca088 (official)

Scored 2026-11-20T23:33:42-0500. Sample sizes: {'books': 8, 'legible': 8, 'spines_measured': 8, 'prices_checked': 8, 'items': 9}

| Metric | Numerator | Denominator | Observed | Target | Pass |
| --- | --- | --- | --- | --- | --- |
| 1. physical book count within 5% | 8 | 8 | 0.0 | <= 0.05 | PASS |
| 2. identification: >=70% of human-legible spines correct, <=3% confidently wrong | 7 | 8 | {'correct': 0.875, 'confidently_wrong': 0.0, 'confidently_wrong_count': 0} | >= 0.70 and <= 0.03 | PASS |
| 3. spine height and thickness within 15% | 6 | 8 | 0.75 | within 15% on both, per book | 6 of 8 within tolerance (75%) |
| 4. book prices within 25% (new asking prices) | 6 | 8 | 0.75 | within 25% per hand-checked book | 6 of 8 within tolerance (75%) |
| 5. >=80% of non-book items found with the correct category | 8 | 9 | 0.8889 | >= 0.80 | PASS |
| 6. floor area within 10% | None | None | None | <= 0.1 | no ground truth |
| 7. wall area within 15% (walls shown only; no floor measured) | 2.31 | 2.156 | 0.0714 | <= 0.15 | PASS |
| 8. complete packet under 5 minutes after Finish | 84.81 | 300 | 84.81 | < 300 s | PASS |

Extra (not a pass bar): ceiling height 2.3 m vs tape 2.27 m, error 1.3%
Extra (not a pass bar): floor width at the wall 0.84 m vs tape 0.9 m, error 6.7%

## 2. identification: >=70% of human-legible spines correct, <=3% confidently wrong

| truth | truth_title | predicted | predicted_title | result |
| --- | --- | --- | --- | --- |
| U1/S1/1 | Mark (Crossway) | pb-0007 | None | not identified / missing |
| U1/S1/2 | Disciplines of a Godly Man | pb-0008 | Disciplines of a godly man | correct |
| U1/S1/3 | No God but One: Allah or Jesus? | pb-0004 | No God but one | correct |
| U1/S1/4 | With: Reimagining the Way You Relate to God | pb-0005 | With | correct |
| U1/S1/5 | The Ikigai Journey | pb-0003 | The Ikigai Journey | correct |
| U1/S1/6 | The Hiding Place | pb-0001 | The Hiding Place | correct |
| U1/S1/7 | Holy Bible, New King James Version | pb-0002 | Holy Bible | correct |
| U1/S1/8 | Every Man's Bible | pb-0006 | Every Man's Bible | correct |

## 3. spine height and thickness within 15%

| truth | title | predicted | height_mm | height_err | thickness_mm | thickness_err | pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U1/S1/1 | Mark (Crossway) | pb-0007 | ['200', 198.0] | 0.01 | ['8', 8.0] | 0.0 | True |
| U1/S1/2 | Disciplines of a Godly Man | pb-0008 | ['225', 229.0] | 0.018 | ['20', 20.0] | 0.0 | True |
| U1/S1/3 | No God but One: Allah or Jesus? | pb-0004 | ['210', 207.0] | 0.014 | ['17', 16.0] | 0.059 | True |
| U1/S1/4 | With: Reimagining the Way You Relate to God | pb-0005 | ['210', 208.0] | 0.01 | ['16', 14.0] | 0.125 | True |
| U1/S1/5 | The Ikigai Journey | pb-0003 | ['200', 196.0] | 0.02 | ['20', 18.0] | 0.1 | True |
| U1/S1/6 | The Hiding Place | pb-0001 | ['175', 157.0] | 0.103 | ['18', 13.0] | 0.278 | False |
| U1/S1/7 | Holy Bible, New King James Version | pb-0002 | ['170', 161.0] | 0.053 | ['35', 46.0] | 0.314 | False |
| U1/S1/8 | Every Man's Bible | pb-0006 | ['205', 210.0] | 0.024 | ['40', 35.0] | 0.125 | True |

## 4. book prices within 25% (new asking prices)

| truth | title | truth_new | truth_url | truth_date | predicted | predicted_url | predicted_date | rel_error | pass | missing_quote | source_type_mismatch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U1/S1/1 | Mark (Crossway) | 6.99 USD | https://www.barnesandnoble.com/w/esv-scripture-journal-crossway/1127194511?ean=9781433560859 | 2026-11-20 | None | None | None | None | False | True | False |
| U1/S1/2 | Disciplines of a Godly Man | 18.99 USD | https://www.barnesandnoble.com/w/disciplines-of-a-godly-man-r-kent-hughes/1116961797?ean=9781433561306 | 2026-11-20 | 18.99 USD | https://www.barnesandnoble.com/w/disciplines-of-a-godly-man-r-kent-hughes/1116961797?ean=9781433561306 | 2026-11-20T15:08:12-0500 | 0.0 | True | False | False |
| U1/S1/3 | No God but One: Allah or Jesus? | 19.99 USD | https://www.gospelpublishers.com/usa/product/no-god-but-one/ | 2026-11-19 | 22.99 USD | https://www.barnesandnoble.com/w/no-god-but-one-nabeel-qureshi/1122965060?ean=9780310522553 | 2026-11-20T15:08:08-0500 | 0.15 | True | False | False |
| U1/S1/4 | With: Reimagining the Way You Relate to God | 19.99 USD | https://www.barnesandnoble.com/w/with-skye-jethani/1102583538?ean=9781595553799 | 2026-11-20 | 19.99 USD | https://www.barnesandnoble.com/w/with-skye-jethani/1102583538?ean=9781595553799 | 2026-11-20T15:08:08-0500 | 0.0 | True | False | False |
| U1/S1/5 | The Ikigai Journey | 15.99 USD | https://www.barnesandnoble.com/w/the-ikigai-journey-hector-garcia/1135161120?ean=9784805315996 | 2026-11-20 | 15.99 USD | https://www.barnesandnoble.com/w/the-ikigai-journey-hector-garcia/1135161120?ean=9784805315996 | 2026-11-20T15:08:08-0500 | 0.0 | True | False | False |
| U1/S1/6 | The Hiding Place | 9.99 USD | https://www.barnesandnoble.com/w/the-hiding-place-corrie-ten-boom/1137831747?ean=9780553256697 | 2026-11-20 | 9.99 USD | https://www.barnesandnoble.com/w/the-hiding-place-corrie-ten-boom/1137831747?ean=9780553256697 | 2026-11-20T15:08:07-0500 | 0.0 | True | False | False |
| U1/S1/7 | Holy Bible, New King James Version | 24.99 USD | https://www.barnesandnoble.com/w/nkjv-thinline-bible-compact-leathersoft-burgundy-red-letter-comfort-print-thomas-nelson/1141620654?ean=9780718075552 | 2026-11-20 | None | None | None | None | False | True | False |
| U1/S1/8 | Every Man's Bible | 59.99 USD | https://www.barnesandnoble.com/w/every-mans-bible-nlt-deluxe-messenger-edition-new-living-translation/1148105594?ean=9781414381084 | 2026-11-20 | 59.99 USD | https://www.barnesandnoble.com/w/every-mans-bible-nlt-new-living-translation/1148105595?ean=9781496466341 | 2026-11-20T15:08:52-0500 | 0.0 | True | False | False |

## 5. >=80% of non-book items found with the correct category

| truth | truth_category | predicted | predicted_description | predicted_category | match_basis | similarity | pass | unmatched_same_category |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phone | electronics | it-0005 | black smartphone | electronics | description | 1.0 | True | None |
| laptop | electronics | it-0010 | black laptop | electronics | description | 1.0 | True | None |
| lamp | lamp | it-0011 | cylindrical table lamp | lamp | description | 1.0 | True | None |
| chair | furniture | it-0009 | black folding chair | furniture | description | 1.0 | True | None |
| face wash | other | None | None | None | None | None | False | ['hand holding a white card', 'tube of lotion', 'cardboard box', 'laundry detergent bottle', 'small cardboard box', 'cardboard box'] |
| body wash | other | it-0004 | large white body wash bottle | other | description | 1.0 | True | None |
| wallet | other | it-0007 | brown leather wallet | other | description | 1.0 | True | None |
| headset | electronics | it-0006 | black over-ear headphones | electronics | category only (check by hand) | 0.0 | True | None |
| pen | other | it-0003 | blue marker pen | other | description | 1.0 | True | None |
