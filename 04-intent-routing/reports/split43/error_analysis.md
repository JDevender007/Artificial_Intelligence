Main model `distilbert_cw` vs baseline `tfidf_lr`, seed 0, test set.

**Paired bootstrap** (macro-F1 distilbert_cw − tfidf_lr): +0.0101, 95% CI [+0.0011, +0.0195], share of resamples with no gain 0.012.

| both right | only baseline right | only main right | both wrong |
|---|---|---|---|
| 2726 | 88 | 120 | 146 |

**Paired bootstrap** (macro-F1 `distilbert_cw` − `distilbert`, same data and seeds, only the loss weighting differs): +0.0030, 95% CI [-0.0008, +0.0066], share of resamples with no gain 0.060.

### 15 weakest intents for `distilbert_cw`

| intent | support | tfidf_lr F1 | distilbert F1 | distilbert_cw F1 |
|---|---|---|---|---|
| pending_transfer | 40 | 0.835 | 0.784 | 0.784 |
| balance_not_updated_after_bank_transfer | 40 | 0.736 | 0.786 | 0.800 |
| topping_up_by_card | 40 | 0.842 | 0.827 | 0.816 |
| why_verify_identity | 40 | 0.864 | 0.816 | 0.816 |
| verify_my_identity | 40 | 0.886 | 0.819 | 0.819 |
| declined_transfer | 40 | 0.892 | 0.841 | 0.841 |
| top_up_failed | 40 | 0.780 | 0.864 | 0.850 |
| top_up_reverted | 40 | 0.831 | 0.861 | 0.854 |
| transfer_timing | 40 | 0.877 | 0.864 | 0.860 |
| compromised_card | 40 | 0.911 | 0.831 | 0.861 |
| order_physical_card | 40 | 0.937 | 0.897 | 0.864 |
| declined_card_payment | 40 | 0.940 | 0.854 | 0.867 |
| card_payment_not_recognised | 40 | 0.864 | 0.867 | 0.867 |
| transfer_not_received_by_recipient | 40 | 0.843 | 0.871 | 0.871 |
| fiat_currency_support | 40 | 0.849 | 0.886 | 0.872 |

### Intents where `tfidf_lr` beats `distilbert_cw` (29)

| intent | tfidf_lr F1 | distilbert_cw F1 |
|---|---|---|
| declined_card_payment | 0.940 | 0.867 |
| order_physical_card | 0.937 | 0.864 |
| verify_my_identity | 0.886 | 0.819 |
| receiving_money | 0.987 | 0.935 |
| pending_transfer | 0.835 | 0.784 |
| declined_transfer | 0.892 | 0.841 |
| compromised_card | 0.911 | 0.861 |
| why_verify_identity | 0.864 | 0.816 |
| top_up_by_card_charge | 0.963 | 0.925 |
| direct_debit_payment_not_recognised | 0.923 | 0.892 |
| card_payment_fee_charged | 0.925 | 0.894 |
| lost_or_stolen_card | 0.914 | 0.884 |
| topping_up_by_card | 0.842 | 0.816 |
| automatic_top_up | 1.000 | 0.974 |
| card_arrival | 0.900 | 0.875 |
| top_up_by_bank_transfer_charge | 0.947 | 0.923 |
| terminate_account | 0.988 | 0.964 |
| get_disposable_virtual_card | 0.911 | 0.892 |
| transfer_timing | 0.877 | 0.860 |
| beneficiary_not_allowed | 0.947 | 0.933 |
| card_delivery_estimate | 0.900 | 0.886 |
| balance_not_updated_after_cheque_or_cash_deposit | 0.962 | 0.949 |
| transfer_fee_charged | 0.975 | 0.962 |
| lost_or_stolen_phone | 0.987 | 0.975 |
| cash_withdrawal_charge | 0.962 | 0.950 |
| disposable_card_limits | 0.921 | 0.909 |
| change_pin | 0.962 | 0.952 |
| exchange_via_app | 0.892 | 0.884 |
| top_up_limits | 0.976 | 0.975 |

### By query length (words)

| words | n | tfidf_lr acc | tfidf_lr macro-F1 | distilbert acc | distilbert macro-F1 | distilbert_cw acc | distilbert_cw macro-F1 |
|---|---|---|---|---|---|---|---|
| 1-5 | 278 | 0.903 | 0.802 | 0.924 | 0.833 | 0.924 | 0.841 |
| 6-10 | 1643 | 0.909 | 0.905 | 0.917 | 0.914 | 0.922 | 0.920 |
| 11-15 | 753 | 0.924 | 0.905 | 0.934 | 0.914 | 0.932 | 0.913 |
| 16-25 | 266 | 0.921 | 0.829 | 0.921 | 0.882 | 0.925 | 0.901 |
| >25 | 140 | 0.914 | 0.852 | 0.893 | 0.864 | 0.900 | 0.869 |

### Top confusions: `tfidf_lr`

| true | predicted | count |
|---|---|---|
| pending_top_up | top_up_failed | 6 |
| transfer_timing | balance_not_updated_after_bank_transfer | 5 |
| top_up_failed | top_up_reverted | 4 |
| card_arrival | card_delivery_estimate | 3 |
| card_payment_wrong_exchange_rate | wrong_exchange_rate_for_cash_withdrawal | 3 |
| fiat_currency_support | supported_cards_and_currencies | 3 |
| fiat_currency_support | exchange_via_app | 3 |
| pin_blocked | card_not_working | 3 |
| transfer_not_received_by_recipient | balance_not_updated_after_bank_transfer | 3 |
| top_up_reverted | top_up_failed | 3 |

### Top confusions: `distilbert`

| true | predicted | count |
|---|---|---|
| why_verify_identity | verify_my_identity | 8 |
| pending_transfer | balance_not_updated_after_bank_transfer | 6 |
| declined_transfer | declined_card_payment | 5 |
| card_delivery_estimate | card_arrival | 4 |
| pin_blocked | change_pin | 4 |
| top_up_reverted | top_up_failed | 4 |
| get_disposable_virtual_card | getting_virtual_card | 4 |
| balance_not_updated_after_bank_transfer | transfer_timing | 4 |
| card_arrival | card_delivery_estimate | 3 |
| fiat_currency_support | exchange_via_app | 3 |

### Top confusions: `distilbert_cw`

| true | predicted | count |
|---|---|---|
| why_verify_identity | verify_my_identity | 8 |
| declined_transfer | declined_card_payment | 5 |
| balance_not_updated_after_bank_transfer | transfer_timing | 5 |
| card_arrival | card_delivery_estimate | 4 |
| fiat_currency_support | exchange_via_app | 4 |
| card_delivery_estimate | card_arrival | 4 |
| pin_blocked | change_pin | 4 |
| top_up_reverted | top_up_failed | 4 |
| pending_transfer | transfer_not_received_by_recipient | 4 |
| pending_transfer | balance_not_updated_after_bank_transfer | 4 |

### Random misclassified test queries (`distilbert_cw`)

| text | true | predicted | conf |
|---|---|---|---|
| How long does a card delivery take? | card_arrival | card_delivery_estimate | 0.72 |
| I am a new customer, and I happened to look at my app and there is a charge I am not familiar with. Could you tell me why the extra charge is there? | extra_charge_on_statement | card_payment_not_recognised | 0.50 |
| my card was not in the mail again can you advise? | card_delivery_estimate | card_arrival | 0.75 |
| I would like to refill my account using SWIFT. | top_up_by_bank_transfer_charge | request_refund | 0.55 |
| Can I get a copy of the card by email? | getting_virtual_card | card_arrival | 0.30 |
| I put money into my account for the minimum balance but the application didn't accept. | top_up_reverted | top_up_failed | 0.20 |
| Is there places where I can't withdraw money? | atm_support | declined_cash_withdrawal | 0.71 |
| someone stole my money | direct_debit_payment_not_recognised | cash_withdrawal_not_recognised | 0.55 |
| I'm really stuck. I don't know why but my card payment has not gone through. | declined_card_payment | pending_card_payment | 0.38 |
| Why is my transfer not done yet? | pending_transfer | transfer_not_received_by_recipient | 0.48 |
| How long does a transfer take to be confirmed? | pending_transfer | balance_not_updated_after_bank_transfer | 0.51 |
| Where will I find my card? | order_physical_card | lost_or_stolen_card | 0.77 |
| My non-physical card will not work | virtual_card_not_working | card_not_working | 0.97 |
| I made an out of country transfer and it hasn't went through yet. | balance_not_updated_after_bank_transfer | pending_transfer | 0.52 |
| What is needed to prove my identity? | verify_my_identity | unable_to_verify_identity | 0.68 |