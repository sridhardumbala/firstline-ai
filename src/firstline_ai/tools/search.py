import re
from ..utils.debug import debug_print
from ..data.products import products

def search_products(query, max_results=4):
    debug_print(f"[PRODUCT_TOOL]: query = {query} ", level="INFO")
    try:
        q = query.lower().strip()
        results = []

        # Price filter extraction
        price_match = re.search(r"(under|less than|below)\s*\$?(\d+)", q)
        price_limit = None
        if price_match:
            price_limit = float(price_match.group(2))
            # Remove price filter phrase from query
            q = re.sub(price_match.group(0), '', q)

        # Brand match
        brands = set(p["brand"].lower() for p in products)
        for brand in brands:
            if brand in q:
                results += [p for p in products if p["brand"].lower() == brand]

        # Category match
        categories = set(p["category"].lower() for p in products)
        for category in categories:
            if category in q:
                results += [p for p in products if p["category"].lower() == category]

        # Keyword match in name/description
        for p in products:
            name_words = p["name"].lower().split()
            desc_words = p["description"].lower().split()
            if any(word in q for word in name_words) or any(word in q for word in desc_words):
                results.append(p)

        # Price filter
        if price_limit is not None:
            results = [p for p in results if p.get("price", 0) <= price_limit]

        # If no results, try partial keyword matches
        if not results:
            keywords = re.findall(r"\w+", q)
            for p in products:
                if any(kw in p["name"].lower() or kw in p["description"].lower() for kw in keywords):
                    results.append(p)

        # Remove duplicates
        seen = set()
        unique_results = []
        for p in results:
            pid = p.get("id", id(p))
            if pid not in seen:
                unique_results.append(p)
                seen.add(pid)

        # Cap results
        final_results = unique_results[:max_results]

        debug_print(f"[PRODUCT_TOOL]: final_results = {final_results} ", level="INFO")

        return {"products": final_results, "count": len(final_results)}
    except Exception as e:
        return {"products": [], "count": 0, "error": str(e)}
    
    # TASK FOR IMPLEMENTATION:
    # - Normalize the query (make it lowercase for easier comparison).
    # - Search products dataset (`products`) in multiple ways:
    #     1. Match by brand (if the brand name is mentioned in the query).
    #     2. Match by category (if the category name is mentioned in the query).
    #     3. If no matches yet, look for query keywords inside product name or description.
    # - Handle price-based searches:
    #     * Support phrases like "under $100", "less than $200", etc.
    #     * Parse the numeric value and filter products by price.
    # - If still no results:
    #     * Split query into keywords.
    #     * Try matching keywords against product name, description, brand, or category.
    # - Remove duplicates from final result set.
    # - Return only up to `max_results` products in a dictionary:
    #     {
    #         "products": [...],
    #         "count": N
    #     }
    # - If no products found, return empty list with count 0.
    # - If there is an error (e.g., parsing failure), return an error field in the response.
    # """
    # NOTE: Implementation is pending. Replace this placeholder with actual logic.
    # For now, just return an empty result structure.
    # return {"products": [], "count": 0}

