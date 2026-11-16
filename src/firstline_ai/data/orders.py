from ..utils.debug import debug_print

debug_print("Preparing retail datasets...")

# Create sample order data
orders = [
  {"id": "ORD6001", "customer": "John Miller", "date": "2025-05-01", "status": "Delivered",
   "products": ["P2001"], "email": "john.miller@example.com", "payment": "Credit Card",
   "address": "1420 Pine Street, Seattle, WA 98101", "total": 160},

  {"id": "ORD6002", "customer": "Emily Johnson", "date": "2025-05-04", "status": "Shipped",
   "products": ["P2002", "P2003"], "email": "emily.johnson@example.com", "payment": "PayPal",
   "address": "78 Oak Avenue, Austin, TX 73301", "tracking": "TRK78921", "total": 165},

  {"id": "ORD6003", "customer": "Michael Davis", "date": "2025-05-08", "status": "Processing",
   "products": ["P2005"], "email": "michael.davis@example.com", "payment": "Debit Card",
   "address": "245 Lakewood Drive, Chicago, IL 60614", "total": 240},

  {"id": "ORD6004", "customer": "Sarah Thompson", "date": "2025-04-25", "status": "Delivered",
   "products": ["P2007", "P2011"], "email": "sarah.thompson@example.com", "payment": "Credit Card",
   "address": "18 Maple Lane, Denver, CO 80203", "total": 233},

  {"id": "ORD6005", "customer": "David Wilson", "date": "2025-05-09", "status": "Processing",
   "products": ["P2008", "P2010"], "email": "david.wilson@example.com", "payment": "Apple Pay",
   "address": "620 Hillcrest Road, San Diego, CA 92103", "total": 363},

  {"id": "ORD6006", "customer": "Jessica Martinez", "date": "2025-05-02", "status": "Shipped",
   "products": ["P2009"], "email": "jessica.martinez@example.com", "payment": "Credit Card",
   "address": "52 Ocean Blvd, Miami, FL 33139", "tracking": "TRK44567", "total": 499}
]

debug_print("Retail datasets prepared successfully.")
