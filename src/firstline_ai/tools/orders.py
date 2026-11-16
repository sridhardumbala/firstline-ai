from ..utils.debug import debug_print
from ..data.orders import orders
from ..data.products import products

import random
import re


def track_order(order_query):
    """
    Track an order based on order number or customer information.

    TASK FOR IMPLEMENTATION:
    - Parse the input `order_query` and determine whether the user provided:
        1. An order number (e.g., "ORD6001", "order 6001", "#6001").
        2. A customer name (e.g., "Emily Johnson").
        3. (Optional for demo/testing) a keyword like "random" to return any order.

    - If an order number is provided:
        * Extract the number from the query (ignore case and optional prefixes like "ord", "order", "#").
        * Search the `orders` dataset for a matching order by its ID.

    - If no order number match:
        * Look for a customer name inside the query.
        * Match case-insensitively against `order["customer"]`.

    - If still no match:
        * For demo purposes, optionally allow returning a random order if "random" is in the query.
        * Otherwise, return an error response:
          {"error": "Order not found. Please provide a valid order number or customer name.", "success": False}

    - Once an order is found:
        * Gather product names by mapping product IDs in the order to the `products` dataset.
        * Derive an `expected_delivery` estimate based on the order status:
            - "Processing" → "Within 2 business days"
            - "Shipped" → "Within 3–5 business days"
            - "Delivered" → "Already delivered"
        * Include tracking number if available.

    - Return a structured response with:
        {
          "order_id": ...,
          "customer": ...,
          "date": ...,
          "status": ...,
          "products": [...],
          "expected_delivery": ...,
          "tracking_number": ...,
          "total": ...,
          "success": True
        }

    - If an error occurs (e.g., parsing failure), return:
        {"error": str(e), "success": False}
    """
    response = {}
    status_to_delivery_estimate_map = {"Processing":"Within 2 business days", "Shipped":"Within 3-5 business days", "Delivered":"Already Delivered"}


    def find_order():
        
        # Try to find order ID patterns (stop at first match)
        order_id_patterns = [
            r"ORD(\d{4,6})",           # ORD1234
            r"order[#\s]+(\d{4,6})",   # order 1234, order #1234
            r"#(\d{4,6})",             # #1234
            r"\b(\d{4,6})\b"           # standalone 4-6 digit number
        ]
        
        for pattern in order_id_patterns:
            match = re.search(pattern, order_query, re.IGNORECASE)
            if match:
                order_id = f"ORD{match.group(1)}"
                for order in orders:
                    if order['id'] == order_id:
                        return order
        
        # If no order found by ID, try customer name
        for order in orders:
            if order['customer'].lower() in order_query.lower():
                return order
        
        # If no order found and query contains "random", return random order
        if "random" in order_query.lower():
            return random.choice(orders)
        
        return None

            
    def build_product_names_list(order):
        product_names = []
        for product_id in order['products']:
            for product in products:
                if product_id == product['id']:
                    product_names.append(product['name'])
        return product_names


    order = find_order()

    # build response
    if order is None:
        return {"error": "Order not found. Please provide a valid order number or customer name.", "success": False}

    # build response
    try:
        response = {
            "order_id": order['id'],
            "customer": order['customer'],
            "date": order['date'],
            "status": order['status'],
            "products": build_product_names_list(order),
            "expected_delivery": status_to_delivery_estimate_map[order['status']],
            "total": order['total'],
            "success": True
            }
        
        # Only add tracking_number if it exists
        if 'tracking' in order and order['tracking']:
            response["tracking_number"] = order['tracking']

        return response
    
    except Exception as e:
        error_response = {"error": str(e), "success": False}
        return error_response






