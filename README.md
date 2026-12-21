# Service Recommendation with Association Rule Learning

Recommending services to customers of [Armut](https://armut.com/), Turkey's largest online services platform, based on which services customers often buy together.

## Business problem

Armut connects service providers with people who need services such as cleaning, renovation or moving. Using customers' past purchases, the goal is to build a recommender that suggests the next service a customer is likely to need, for example "customers who booked a sofa cleaning often also book a carpet cleaning".

## Data

Each row is one service bought by a customer.

| Column | Description |
|---|---|
| `UserId` | Customer ID |
| `ServiceId` | Anonymised service. The same ServiceId means a different service in each category (e.g. ServiceId 4 is radiator cleaning in category 7, but furniture assembly in category 2). |
| `CategoryId` | Anonymised category (e.g. cleaning, moving, renovation) |
| `CreateDate` | Date and time of the purchase |

> The dataset is private and is not included in this repository.

## Method

1. **Service ID:** because a ServiceId has a different meaning in each category, every service is identified by `ServiceId_CategoryId` (e.g. `2_0`).
2. **Baskets:** the data have no invoices, so a basket is defined as **all services that one customer bought in one month**.
3. **Basket matrix:** one row per basket and one column per service (True if the service is in the basket).
4. **Association rules** with the Apriori algorithm (minimum support 1%). Each rule *A → B* is measured by:
   - **support:** share of baskets that contain both A and B
   - **confidence:** share of baskets with A that also contain B
   - **lift:** how much more likely B is when A is in the basket, compared with B alone (lift > 1 means a positive association)
5. **Recommendation:** for a service that a customer just bought, take the rules that start with exactly this service, sort them by lift and return the services on the right-hand side.

## How to run

```bash
pip install -r requirements.txt
python arl_recommender.py --data data/armut_data.csv --service 2_0 --n 3
```

The script prints the strongest rules and the recommended services for the given service.

## Tech stack

Python, pandas, mlxtend
