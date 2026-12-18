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
