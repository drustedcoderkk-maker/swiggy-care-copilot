## Comparison of the two classifiers (F1 on the 180 test tickets)

|                       |   tfidf_logreg |   embedding_mlp |
|:----------------------|---------------:|----------------:|
| app_or_account        |          0.918 |           0.968 |
| food_quality          |          0.966 |           0.983 |
| late_delivery         |          0.951 |           0.949 |
| payment_failure       |          0.968 |           1     |
| refund_status         |          0.947 |           0.933 |
| wrong_or_missing_item |          0.951 |           0.967 |
| macro-F1              |          0.95  |           0.967 |

## Misclassified test tickets and likely causes

All 11 tickets misclassified by at least one classifier contain a second, distracting complaint. The MLP made 6 errors and TF-IDF made 9; 4 were shared.

| ticket_text                                                                                                                                                  | category              | pred_tfidf            | pred_mlp              | wrong_in   | likely_cause                                                                                                      |
|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:----------------------|:-----------|:------------------------------------------------------------------------------------------------------------------|
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | wrong_or_missing_item | both       | Distracting clause (wrong item, extra side) is longer and more distinctive than the real refund complaint.        |
| cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | app_or_account        | both       | Second complaint dominates, with strong app words (app, crashes, cart).                                           |
| MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | late_delivery         | both       | Second complaint has many late-delivery cues (taking forever, tracker stuck).                                     |
| the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery         | app_or_account        | app_or_account        | both       | Both clauses are equally long and strong, so the ticket is genuinely ambiguous.                                   |
| My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665                                  | late_delivery         | late_delivery         | refund_status         | mlp only   | 'refund' is a strong refund_status cue, so the embedding followed the second complaint.                           |
| The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality          | food_quality          | refund_status         | mlp only   | The refund clause is longer than the food-quality clause and dominates the embedding.                             |
| refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | refund_status         | tfidf only | Vocabulary overlap: transaction, balance and money appear in both categories.                                     |
| FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART                                                          | food_quality          | app_or_account        | food_quality          | tfidf only | Distinctive app words (app, crashes, cart) outweigh the food words in a word-count model.                         |
| kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck                                        | app_or_account        | late_delivery         | app_or_account        | tfidf only | The distracting clause has more late-delivery words than the true clause has app words.                           |
| the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101                     | food_quality          | wrong_or_missing_item | food_quality          | tfidf only | Vocabulary overlap: 'item', 'missing' and 'delivery' point to another category.                                   |
| unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account        | payment_failure       | app_or_account        | tfidf only | The word 'delivery' and the payment clause pull it away; a bag of words cannot tell which clause is the main one. |

## Classifier chosen for routing

I choose the embedding + PyTorch network because it has the higher macro-F1 (0.967 vs 0.950) and fewer errors (6 vs 9), as it captures the meaning of a sentence rather than counting words. This choice was made on the test set, so the gap is slightly optimistic, and it is only 3 tickets.
