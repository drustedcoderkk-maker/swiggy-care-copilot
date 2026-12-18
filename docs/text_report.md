# Part C: Ticket text report

## Five tickets before and after cleaning

| original | after preprocess |
|:--|:--|
| the wallet payment did not go through yet money is gone, also unable to update my delivery address in the application | wallet payment did money gone unabl updat deliveri address applic |
| the promo code field does not load and the screen goes blank, need a quick solution | promo code field doe load screen goe blank need quick solut |
| I have been waiting since 46 minutes beyond the promised time, please help | wait minut promis time help |
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | cancel order week money return pack wrong item forgot extra urgent |
| food still has not reached me after waiting so long, kindly resolve | food reach wait long kindli resolv |

## Stemming vs lemmatization

I chose stemming (Porter). On three words from this corpus the two techniques differ: 'goes' becomes 'goe' under stemming but 'go' under lemmatization, 'does' becomes 'doe' but 'do', and 'delivery' becomes 'deliveri' but stays 'delivery'. The stems are not real words, but that does not matter for routing: the classifier only needs related forms of a word (for example deliver and delivered, which both become 'deliv') to map to the same feature, and stemming does this quickly without needing a dictionary download.

## Bag of Words and TF-IDF

Vocabulary size: 170

| matrix | shape | zero cells (%) |
|:--|:--|--:|
| Bag of Words | 900 x 170 | 96.13 |
| TF-IDF | 900 x 170 | 96.13 |

## Class balance

| category              |   count |
|:----------------------|--------:|
| refund_status         |     150 |
| wrong_or_missing_item |     150 |
| payment_failure       |     150 |
| late_delivery         |     150 |
| app_or_account        |     150 |
| food_quality          |     150 |

## Manual TF-IDF

Ticket index 0: "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed words (5): promis refund come account disappoint

- Count of 'refund' in this ticket: 1
- TF = 1 / 5 = 0.2000
- Tickets containing 'refund': 129 of 900
- IDF = ln(900 / 129) = 1.9426 (natural log)
- TF-IDF = 0.2000 x 1.9426 = 0.3885

Five highest-scoring terms in this ticket:

| term | TF-IDF |
|:--|--:|
| come | 0.7167 |
| promis | 0.5627 |
| account | 0.5225 |
| disappoint | 0.5079 |
| refund | 0.3885 |

## Classifier 1: TF-IDF + logistic regression

Vectoriser fitted on the 720 training tickets only; test set = 180 tickets (30 per class).

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |       0.903 |    0.933 |      0.918 |        30 |
| food_quality          |       1     |    0.933 |      0.966 |        30 |
| late_delivery         |       0.935 |    0.967 |      0.951 |        30 |
| payment_failure       |       0.938 |    1     |      0.968 |        30 |
| refund_status         |       1     |    0.9   |      0.947 |        30 |
| wrong_or_missing_item |       0.935 |    0.967 |      0.951 |        30 |
| macro avg             |       0.952 |    0.95  |      0.95  |       180 |

### Confusion matrix (rows = true, columns = predicted)

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               28 |              0 |               1 |                 1 |               0 |                       0 |
| food_quality          |                1 |             28 |               0 |                 0 |               0 |                       1 |
| late_delivery         |                1 |              0 |              29 |                 0 |               0 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 1 |              27 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

## Classifier 2: sentence embeddings + PyTorch network

Architecture: Linear(384, 64), ReLU, Dropout(0.3), Linear(64, 6). Adam, learning rate 0.001, weight decay 1e-4, 150 epochs, full batch.

### Training loss every 10 epochs

|   epoch |   train_loss |
|--------:|-------------:|
|      10 |       1.7293 |
|      20 |       1.6204 |
|      30 |       1.4769 |
|      40 |       1.3027 |
|      50 |       1.117  |
|      60 |       0.9373 |
|      70 |       0.7675 |
|      80 |       0.6278 |
|      90 |       0.5179 |
|     100 |       0.4226 |
|     110 |       0.3709 |
|     120 |       0.3076 |
|     130 |       0.2749 |
|     140 |       0.2512 |
|     150 |       0.2177 |

### Test results

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |       0.938 |    1     |      0.968 |        30 |
| food_quality          |       1     |    0.967 |      0.983 |        30 |
| late_delivery         |       0.966 |    0.933 |      0.949 |        30 |
| payment_failure       |       1     |    1     |      1     |        30 |
| refund_status         |       0.933 |    0.933 |      0.933 |        30 |
| wrong_or_missing_item |       0.967 |    0.967 |      0.967 |        30 |
| macro avg             |       0.967 |    0.967 |      0.967 |       180 |

Training accuracy: 0.961; test accuracy: 0.967.

### Confusion matrix (rows = true, columns = predicted)

|                       |   app_or_account |   food_quality |   late_delivery |   payment_failure |   refund_status |   wrong_or_missing_item |
|:----------------------|-----------------:|---------------:|----------------:|------------------:|----------------:|------------------------:|
| app_or_account        |               30 |              0 |               0 |                 0 |               0 |                       0 |
| food_quality          |                0 |             29 |               0 |                 0 |               1 |                       0 |
| late_delivery         |                1 |              0 |              28 |                 0 |               1 |                       0 |
| payment_failure       |                0 |              0 |               0 |                30 |               0 |                       0 |
| refund_status         |                1 |              0 |               0 |                 0 |              28 |                       1 |
| wrong_or_missing_item |                0 |              0 |               1 |                 0 |               0 |                      29 |

### Overfitting check

The training loss falls steadily from 1.73 to 0.22 and was still decreasing at epoch 150, so the network is not overfitting yet. Training accuracy (0.961) is no higher than test accuracy (0.967), so the model generalises, helped by dropout (0.3) and weight decay (1e-4), which stop the network relying on single features and keep its weights small.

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
