Main model `distilbert_cw` vs baseline `tfidf_lr`, seed 0, test set.

**Paired bootstrap** (macro-F1 distilbert_cw − tfidf_lr): +0.0130, 95% CI [+0.0040, +0.0221], share of resamples with no gain 0.001.

| both right | only baseline right | only main right | both wrong |
|---|---|---|---|
| 2731 | 79 | 119 | 151 |

**Paired bootstrap** (macro-F1 `distilbert_cw` − `distilbert`, same data and seeds, only the loss weighting differs): +0.0111, 95% CI [+0.0065, +0.0167], share of resamples with no gain 0.000.

### 15 weakest intents for `distilbert_cw`

| intent | support | tfidf_lr F1 | distilbert F1 | distilbert_cw F1 |
|---|---|---|---|---|
| why_verify_identity | 40 | 0.864 | 0.795 | 0.785 |
| verify_my_identity | 40 | 0.846 | 0.785 | 0.819 |
| topping_up_by_card | 40 | 0.880 | 0.800 | 0.821 |
| declined_transfer | 40 | 0.877 | 0.824 | 0.824 |
| compromised_card | 40 | 0.900 | 0.849 | 0.838 |
| declined_card_payment | 40 | 0.918 | 0.867 | 0.848 |
| pending_transfer | 40 | 0.810 | 0.761 | 0.850 |
| reverted_card_payment? | 40 | 0.881 | 0.847 | 0.854 |
| balance_not_updated_after_bank_transfer | 40 | 0.747 | 0.816 | 0.857 |
| card_payment_not_recognised | 40 | 0.872 | 0.790 | 0.857 |
| declined_cash_withdrawal | 40 | 0.892 | 0.870 | 0.860 |
| fiat_currency_support | 40 | 0.877 | 0.846 | 0.864 |
| top_up_reverted | 40 | 0.825 | 0.846 | 0.868 |
| transfer_into_account | 40 | 0.886 | 0.914 | 0.872 |
| card_payment_fee_charged | 40 | 0.937 | 0.881 | 0.874 |

### Intents where `tfidf_lr` beats `distilbert_cw` (25)

| intent | tfidf_lr F1 | distilbert_cw F1 |
|---|---|---|
| why_verify_identity | 0.864 | 0.785 |
| declined_card_payment | 0.918 | 0.848 |
| card_payment_fee_charged | 0.937 | 0.874 |
| compromised_card | 0.900 | 0.838 |
| topping_up_by_card | 0.880 | 0.821 |
| declined_transfer | 0.877 | 0.824 |
| Refund_not_showing_up | 0.974 | 0.925 |
| supported_cards_and_currencies | 0.952 | 0.916 |
| declined_cash_withdrawal | 0.892 | 0.860 |
| lost_or_stolen_card | 0.914 | 0.884 |
| reverted_card_payment? | 0.881 | 0.854 |
| verify_my_identity | 0.846 | 0.819 |
| lost_or_stolen_phone | 0.987 | 0.963 |
| direct_debit_payment_not_recognised | 0.909 | 0.892 |
| card_payment_not_recognised | 0.872 | 0.857 |
| transfer_into_account | 0.886 | 0.872 |
| beneficiary_not_allowed | 0.961 | 0.947 |
| top_up_by_cash_or_cheque | 0.950 | 0.937 |
| top_up_by_card_charge | 0.963 | 0.950 |
| fiat_currency_support | 0.877 | 0.864 |
| age_limit | 0.988 | 0.976 |
| country_support | 0.963 | 0.951 |
| change_pin | 0.974 | 0.963 |
| exchange_rate | 0.938 | 0.929 |
| transfer_timing | 0.895 | 0.894 |

### By query length (words)

| words | n | tfidf_lr acc | tfidf_lr macro-F1 | distilbert acc | distilbert macro-F1 | distilbert_cw acc | distilbert_cw macro-F1 |
|---|---|---|---|---|---|---|---|
| 1-5 | 278 | 0.903 | 0.775 | 0.917 | 0.816 | 0.924 | 0.850 |
| 6-10 | 1643 | 0.907 | 0.903 | 0.909 | 0.906 | 0.925 | 0.922 |
| 11-15 | 753 | 0.923 | 0.901 | 0.930 | 0.911 | 0.934 | 0.918 |
| 16-25 | 266 | 0.914 | 0.841 | 0.902 | 0.873 | 0.921 | 0.893 |
| >25 | 140 | 0.929 | 0.858 | 0.914 | 0.883 | 0.893 | 0.867 |

### Top confusions: `tfidf_lr`

| true | predicted | count |
|---|---|---|
| top_up_failed | top_up_reverted | 5 |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 5 |
| card_payment_wrong_exchange_rate | wrong_exchange_rate_for_cash_withdrawal | 4 |
| verify_my_identity | why_verify_identity | 4 |
| card_arrival | card_delivery_estimate | 3 |
| fiat_currency_support | exchange_via_app | 3 |
| pin_blocked | card_not_working | 3 |
| pending_top_up | top_up_failed | 3 |
| card_acceptance | card_not_working | 3 |
| top_up_reverted | top_up_failed | 3 |

### Top confusions: `distilbert`

| true | predicted | count |
|---|---|---|
| why_verify_identity | verify_my_identity | 8 |
| card_arrival | card_delivery_estimate | 5 |
| fiat_currency_support | exchange_via_app | 5 |
| card_payment_not_recognised | direct_debit_payment_not_recognised | 5 |
| declined_transfer | declined_card_payment | 5 |
| pending_transfer | transfer_not_received_by_recipient | 5 |
| get_disposable_virtual_card | getting_virtual_card | 5 |
| balance_not_updated_after_bank_transfer | transfer_timing | 5 |
| verify_my_identity | why_verify_identity | 4 |
| verify_my_identity | unable_to_verify_identity | 4 |

### Top confusions: `distilbert_cw`

| true | predicted | count |
|---|---|---|
| why_verify_identity | verify_my_identity | 8 |
| declined_transfer | declined_card_payment | 6 |
| card_arrival | card_delivery_estimate | 5 |
| get_disposable_virtual_card | getting_virtual_card | 5 |
| verify_my_identity | why_verify_identity | 5 |
| reverted_card_payment? | declined_card_payment | 4 |
| balance_not_updated_after_bank_transfer | transfer_timing | 4 |
| fiat_currency_support | exchange_via_app | 3 |
| exchange_via_app | fiat_currency_support | 3 |
| wrong_amount_of_cash_received | declined_cash_withdrawal | 3 |

### Random misclassified test queries (`distilbert_cw`)

| text | true | predicted | conf |
|---|---|---|---|
| How long does a card delivery take? | card_arrival | card_delivery_estimate | 0.65 |
| Why am I being charged more ? | card_payment_wrong_exchange_rate | card_payment_fee_charged | 0.80 |
| Do you offer additional currency options? | fiat_currency_support | exchange_via_app | 0.74 |
| Will a transfer incur a fee? | top_up_by_bank_transfer_charge | transfer_fee_charged | 0.86 |
| Can I get a copy of the card by email? | getting_virtual_card | card_linking | 0.55 |
| I believe my money did not go through with my top up, was there a problem on your end? | top_up_reverted | top_up_failed | 0.90 |
| How do I freeze my account? | compromised_card | terminate_account | 0.82 |
| what is this charge on my account | direct_debit_payment_not_recognised | card_payment_not_recognised | 0.76 |
| I was attempting to purchase a golf club off eBay yesterday, but my credit card was declined. I tried multiple times, and again this morning. Can you check into my card please? | declined_transfer | declined_card_payment | 0.56 |
| I would like to know why my payment is still pending, can you help? | pending_transfer | pending_card_payment | 0.98 |
| Is a non-electronic card available as well | order_physical_card | virtual_card_not_working | 0.27 |
| How much does it cost in fees to use your card? | order_physical_card | card_payment_fee_charged | 0.91 |
| When will my transfer be available in my account. | balance_not_updated_after_bank_transfer | transfer_timing | 0.91 |
| What is needed to prove my identity? | verify_my_identity | unable_to_verify_identity | 0.96 |
| Is there any way to verify who I am? | verify_my_identity | why_verify_identity | 0.68 |