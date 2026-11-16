from ..utils.debug import debug_print

debug_print("Preparing retail datasets...")

# Create sample product data
products = [
  {"id": "P2001", "name": "Nike Air Max 270", "category": "Footwear", "brand": "Nike",
   "price": 160, "stock": 25, "rating": 4.6, "description": "Lightweight running shoes with Max Air cushioning"},

  {"id": "P2002", "name": "Adidas Stan Smith", "category": "Footwear", "brand": "Adidas",
   "price": 95, "stock": 20, "rating": 4.5, "description": "Classic white leather sneakers with green accents"},

  {"id": "P2003", "name": "Levi’s 511 Slim Fit Jeans", "category": "Clothing", "brand": "Levi’s",
   "price": 70, "stock": 30, "rating": 4.4, "description": "Slim-fit stretch denim jeans, mid-rise, tapered leg"},

  {"id": "P2004", "name": "Gucci Marmont Leather Belt", "category": "Accessories", "brand": "Gucci",
   "price": 520, "stock": 8, "rating": 4.7, "description": "Matelassé leather belt with iconic Double G buckle"},

  {"id": "P2005", "name": "North Face ThermoBall Jacket", "category": "Outerwear", "brand": "The North Face",
   "price": 240, "stock": 12, "rating": 4.6, "description": "Packable insulated jacket with lightweight warmth"},

  {"id": "P2006", "name": "Calvin Klein Cotton T-Shirt", "category": "Clothing", "brand": "Calvin Klein",
   "price": 35, "stock": 40, "rating": 4.2, "description": "Classic crewneck cotton tee, slim fit"},

  {"id": "P2007", "name": "Birkenstock Arizona Sandals", "category": "Footwear", "brand": "Birkenstock",
   "price": 135, "stock": 18, "rating": 4.5, "description": "Comfort sandals with contoured cork-latex footbed"},

  {"id": "P2008", "name": "Kate Spade Tote Bag", "category": "Accessories", "brand": "Kate Spade",
   "price": 298, "stock": 10, "rating": 4.6, "description": "Leather tote bag with spacious interior and gold hardware"},

  {"id": "P2009", "name": "AllSaints Leather Moto Jacket", "category": "Outerwear", "brand": "AllSaints",
   "price": 499, "stock": 5, "rating": 4.8, "description": "Premium lambskin biker jacket with asymmetric zip"},

  {"id": "P2010", "name": "Converse Chuck Taylor High Top", "category": "Footwear", "brand": "Converse",
   "price": 65, "stock": 22, "rating": 4.3, "description": "Iconic canvas sneakers with rubber sole and lace-up design"},

  {"id": "P2011", "name": "Ralph Lauren Polo Shirt", "category": "Clothing", "brand": "Ralph Lauren",
   "price": 98, "stock": 28, "rating": 4.5, "description": "Classic short-sleeve polo with embroidered pony logo"},

  {"id": "P2012", "name": "Ugg Classic Short Boots", "category": "Footwear", "brand": "Ugg",
   "price": 170, "stock": 15, "rating": 4.7, "description": "Sheepskin boots with cozy wool lining"}
]

debug_print("Retail datasets prepared successfully.")
