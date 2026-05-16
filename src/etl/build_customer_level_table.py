import numpy as np
import pandas as pd

customers = pd.read_csv('/Users/evastahovskaa/llm_xai/LLM-based-Explanations/data_raw/olist_customers_dataset.csv')
order_items = pd.read_csv('/Users/evastahovskaa/llm_xai/LLM-based-Explanations/data_raw/olist_order_items_dataset.csv')
payments = pd.read_csv('/Users/evastahovskaa/llm_xai/LLM-based-Explanations/data_raw/olist_order_payments_dataset.csv')
reviews = pd.read_csv('/Users/evastahovskaa/llm_xai/LLM-based-Explanations/data_raw/olist_order_reviews_dataset.csv')
orders = pd.read_csv('/Users/evastahovskaa/llm_xai/LLM-based-Explanations/data_raw/olist_orders_dataset.csv')
products = pd.read_csv('/Users/evastahovskaa/llm_xai/LLM-based-Explanations/data_raw/olist_products_dataset.csv')

# Removing duplicate and missing values

customers = customers.dropna()
customers = customers.drop_duplicates()

order_items = order_items.dropna()
order_items = order_items.drop_duplicates()

payments = payments.dropna()
payments = payments.drop_duplicates()

orders = orders.dropna()
orders = orders.drop_duplicates()

products = products.dropna()
products = products.drop_duplicates()

customer_payments = pd.merge(orders, payments, on = 'order_id')
customer_order_items = pd.merge(orders, order_items, on = 'order_id')
customer_order_items_with_category = pd.merge(customer_order_items, products, on = 'product_id')
orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp']) #string to date 
customer_reviews = pd.merge(orders, reviews, on = 'order_id')


# Location: city and state
location = pd.DataFrame({
    'customer_id': customers['customer_id'],
    'state': customers['customer_state'],        
    'city': customers['customer_city'],
})

# Recency: time since the customer’s most recent purchase
recency = (
    (pd.to_datetime('today') - orders.groupby('customer_id')['order_purchase_timestamp'].max())
    .dt.days
    .reset_index()
    .rename(columns={'order_purchase_timestamp': 'recency'})
    )

# Frequency: number of completed purchases
frequency = (orders.groupby('customer_id')['order_id'].count()).reset_index().rename(columns={'order_id': 'frequency'})

# Monetary: total spending across all orders
monetary = (customer_payments.groupby('customer_id')['payment_value'].sum()).reset_index().rename(columns={'payment_value': 'monetary'})     

# distribution of product categories purchased
product_categories_distribution = (customer_order_items_with_category.groupby('customer_id')['product_category_name'].nunique()).reset_index().rename(columns={'product_category_name': 'product_categories_distribution'})     
    
# total number of items bought
bought_items_number = (customer_order_items.groupby('customer_id')['order_item_id'].count()).reset_index().rename(columns={'order_item_id': 'bought_items_number'})

# average basket value
avg_basket_value = (customer_payments.groupby('customer_id')['payment_value'].mean()).reset_index().rename(columns={'payment_value': 'avg_basket_value'})     

# review behaviour
avg_review_score = (customer_reviews.groupby('customer_id')['review_score'].mean()).reset_index().rename(columns={'review_score': 'avg_review_score'})    
    
merge1 = pd.merge(location, recency, on = 'customer_id')
merge2 = pd.merge(merge1, frequency, on = 'customer_id')
merge3 = pd.merge(merge2, monetary, on = 'customer_id')
merge4 = pd.merge(merge3, product_categories_distribution, on = 'customer_id')
merge5 = pd.merge(merge4, bought_items_number, on = 'customer_id')
merge6 = pd.merge(merge5, avg_basket_value, on = 'customer_id')
customer_level_table = pd.merge(merge6, avg_review_score, on = 'customer_id')

print(customer_level_table.info())

customer_level_table.to_csv('customer_level_table.csv', index=False) 






