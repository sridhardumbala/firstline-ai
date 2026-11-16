from ..utils.debug import debug_print

debug_print("Preparing return policy datasets...")

# Create return policy information
# If time permits we can work on converting https://www.nordstrom.com/browse/customer-service/return-policy?origin=footer&cm_sp=corp-_-corp_CustomerService-_-globalfooternav_retexchg into embeddings into vectorDB
return_policies = {
  "GeneralPolicy": {
    "return_window": "No set time limit",
    "conditions": [
      "Items should be in new or gently used condition",
      "Original tags or packaging recommended",
      "Proof of purchase required"
    ],
    "exceptions": [
      "Final sale and clearance items may not be returnable",
      "Personalized, altered, or hygiene-sensitive items (e.g., worn earrings, used undergarments) cannot be returned"
    ]
  },
  "CategoryPolicies": {
    "Footwear": {
      "return_window": "No set time limit",
      "conditions": [
        "Shoes must be in unworn condition",
        "Original box or packaging recommended",
        "Proof of purchase required"
      ],
      "exceptions": [
        "Final sale and clearance items may not be returnable",
        "Personalized or custom footwear cannot be returned"
      ]
    },
    "Clothing": {
      "return_window": "No set time limit",
      "conditions": [
        "Garments must be unwashed and undamaged",
        "Original tags should be attached",
        "Proof of purchase required"
      ],
      "exceptions": [
        "Final sale and altered items cannot be returned",
        "Undergarments and swimwear must have hygiene liner intact"
      ]
    },
    "Accessories": {
      "return_window": "No set time limit",
      "conditions": [
        "Items must be unused and undamaged",
        "Original packaging recommended",
        "Proof of purchase required"
      ],
      "exceptions": [
        "Personalized or engraved accessories cannot be returned",
        "Opened beauty products may have restrictions"
      ]
    },
    "Outerwear": {
      "return_window": "No set time limit",
      "conditions": [
        "Coats and jackets must be in new condition",
        "Tags should be attached",
        "Proof of purchase required"
      ],
      "exceptions": [
        "Final sale clearance outerwear not eligible",
        "Items with signs of wear cannot be returned"
      ]
    },
    "Handbags": {
      "return_window": "No set time limit",
      "conditions": [
        "Bag must be unused and undamaged",
        "All original tags, straps, and dust bags included",
        "Proof of purchase required"
      ],
      "exceptions": [
        "Luxury designer handbags may have stricter return requirements",
        "Final sale items not eligible"
      ]
    },
    "Jewelry": {
      "return_window": "No set time limit",
      "conditions": [
        "Items must be unworn and undamaged",
        "Original packaging or gift box recommended",
        "Proof of purchase required"
      ],
      "exceptions": [
        "Custom or engraved jewelry cannot be returned",
        "Worn earrings cannot be returned for hygiene reasons"
      ]
    },
    "Beauty": {
      "return_window": "No set time limit",
      "conditions": [
        "Most items can be returned even if opened",
        "Proof of purchase required"
      ],
      "exceptions": [
        "Final sale promotional beauty kits cannot be returned",
        "Heavily used products may not be accepted"
      ]
    }
  }
}

