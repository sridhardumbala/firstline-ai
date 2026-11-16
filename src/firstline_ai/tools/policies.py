# src/firstline_ai/tools/policies.py
from typing import Dict, Any, List, Union
from ..utils.debug import debug_print
from ..data.return_policies import return_policies
from ..data.products import products
import json
import os

def get_return_policy(query: str) -> Dict[str, Any]:
    debug_print(f"[RETURN_POLICY_TOOL]: query = {query}", level="INFO")
    """
    Get return policy information based on product category.
    """

    try:
        # Load datasets
        #return_policies = _load_return_policies()
        #products = _load_products()

        if not return_policies:
            debug_print("[RETURN_POLICY_TOOL]: No return_policies loaded.", level="ERROR")
            return {"policies": [], "count": 0, "error": "No return policies available."}

        query_lower = query.lower().strip()
        matched_policies = []

        # Strategy a: Direct category match
        category_match = _find_category_match(query_lower, return_policies)
        if category_match:
            debug_print(f"[RETURN_POLICY_TOOL]: Direct category match found → {category_match}", level="INFO")
            matched_policies.append(category_match)

        # Strategy b: Product-based match
        if not matched_policies:
            product_match = _find_product_match(query_lower, products, return_policies)
            if product_match:
                debug_print(f"[RETURN_POLICY_TOOL]: Product/brand match found → {product_match}", level="INFO")
                matched_policies.append(product_match)

        # Strategy c: Fallback to general policy
        if not matched_policies:
            fallback_policy = _get_fallback_policy(return_policies)
            if fallback_policy:
                debug_print(f"[RETURN_POLICY_TOOL]: Fallback policy applied → {fallback_policy}", level="INFO")
                matched_policies.append(fallback_policy)
            else:
                debug_print("[RETURN_POLICY_TOOL]: No fallback policy available.", level="WARNING")

        debug_print(f"[RETURN_POLICY_TOOL]: Final matched policies = {matched_policies}", level="INFO")

        return {
            "policies": matched_policies,
            "count": len(matched_policies)
        }

    except Exception as e:
        debug_print(f"[RETURN_POLICY_TOOL]: Exception occurred → {e}", level="ERROR")
        return {"policies": [], "count": 0, "error": str(e)}
   
def _find_category_match(query: str, return_policies: Dict[str, Any]) -> Union[Dict[str, Any], None]:
    """Find direct category match in query."""
    for category_key, policy in return_policies.get("CategoryPolicies").items():
        category_name = policy.get("category", category_key).lower()
        if category_name in query or category_key.lower() in query:
            debug_print(f"[RETURN_POLICY_TOOL]: Category '{category_name}' matched in query.", level="DEBUG")
            return {
                "category": policy.get("category", category_key),
                "return_window": policy.get("return_window", "Unknown"),
                "conditions": policy.get("conditions", []),
                "exceptions": policy.get("exceptions", [])
            }
    return None

def _find_product_match(query: str, products: List[Dict[str, Any]], return_policies: Dict[str, Any]) -> Union[Dict[str, Any], None]:
    """Find product or brand match and return corresponding policy."""
    for product in products:
        product_name = product.get("name", "").lower()
        brand = product.get("brand", "").lower()

        if (product_name and product_name in query) or (brand and brand in query):
            category = product.get("category", "")
            debug_print(f"[RETURN_POLICY_TOOL]: Product '{product_name}' or brand '{brand}' matched. Category = {category}", level="DEBUG")

            for policy_key, policy in return_policies.items():
                if (policy.get("category", "").lower() == category.lower() or 
                    policy_key.lower() == category.lower()):
                    return {
                        "category": policy.get("category", category),
                        "return_window": policy.get("return_window", "Unknown"),
                        "conditions": policy.get("conditions", []),
                        "exceptions": policy.get("exceptions", [])
                    }
    return None

def _get_fallback_policy(return_policies: Dict[str, Any]) -> Union[Dict[str, Any], None]:
    """Get fallback policy - either GeneralPolicy or first available."""
    if "GeneralPolicy" in return_policies:
        debug_print("[RETURN_POLICY_TOOL]: Using GeneralPolicy fallback", level="DEBUG")
        policy = return_policies["GeneralPolicy"]
        return {
            "category": policy.get("category", "General"),
            "return_window": policy.get("return_window", "Unknown"),
            "conditions": policy.get("conditions", []),
            "exceptions": policy.get("exceptions", [])
        }

    if return_policies:
        first_key = next(iter(return_policies))
        debug_print(f"[RETURN_POLICY_TOOL]: Using first available policy fallback ({first_key})", level="DEBUG")
        policy = return_policies[first_key]
        return {
            "category": policy.get("category", first_key),
            "return_window": policy.get("return_window", "Unknown"),
            "conditions": policy.get("conditions", []),
            "exceptions": policy.get("exceptions", [])
        }

    return None
