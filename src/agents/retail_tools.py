ONLINE_RETAIL_ORDERS = {
    "536365": {
        "invoice_no": "536365",
        "customer_id": "17850",
        "country": "United Kingdom",
        "order_date": "2026-11-24",
        "status": "Delivered",
        "carrier": "DHL Express",
        "tracking_id": "DHL-8841209",
        "items": [
            {"stock_code": "85123A", "description": "WHITE HANGING HEART T-LIGHT HOLDER", "qty": 6, "unit_price": 2.55},
            {"stock_code": "71053", "description": "WHITE METAL LANTERN", "qty": 6, "unit_price": 3.39}
        ],
        "total_amount": 35.64
    },
    "536370": {
        "invoice_no": "536370",
        "customer_id": "12583",
        "country": "France",
        "order_date": "2026-11-28",
        "status": "In Transit",
        "carrier": "FedEx International",
        "tracking_id": "FX-4490123",
        "items": [
            {"stock_code": "22728", "description": "ALARM CLOCK BAKELIKE PINK", "qty": 24, "unit_price": 3.75},
            {"stock_code": "22727", "description": "ALARM CLOCK BAKELIKE RED", "qty": 24, "unit_price": 3.75}
        ],
        "total_amount": 180.00
    },
    "536381": {
        "invoice_no": "536381",
        "customer_id": "15311",
        "country": "United Kingdom",
        "order_date": "2026-11-30",
        "status": "Processing",
        "carrier": "Royal Mail Tracked",
        "tracking_id": "Pending Warehouse Dispatch",
        "items": [
            {"stock_code": "RM-AUD-001", "description": "RETAILMIND PULSE ANC EARBUDS", "qty": 2, "unit_price": 79.99},
            {"stock_code": "RM-APP-002", "description": "AEROFLEX ALL-WEATHER JACKET", "qty": 1, "unit_price": 119.00}
        ],
        "total_amount": 278.98
    }
}

ONLINE_RETAIL_INVENTORY = {
    "85123A": {"stock_code": "85123A", "description": "WHITE HANGING HEART T-LIGHT HOLDER", "in_stock": 142, "warehouse": "UK-MIDLANDS-01", "unit_price": 2.55},
    "71053": {"stock_code": "71053", "description": "WHITE METAL LANTERN", "in_stock": 58, "warehouse": "UK-MIDLANDS-01", "unit_price": 3.39},
    "22728": {"stock_code": "22728", "description": "ALARM CLOCK BAKELIKE PINK", "in_stock": 0, "warehouse": "EU-PARIS-02", "unit_price": 3.75, "restock_eta": "2026-12-06"},
    "RM-AUD-001": {"stock_code": "RM-AUD-001", "description": "RETAILMIND PULSE ANC EARBUDS", "in_stock": 34, "warehouse": "IN-BLR-01", "unit_price": 79.99},
    "RM-APP-002": {"stock_code": "RM-APP-002", "description": "AEROFLEX ALL-WEATHER JACKET", "in_stock": 12, "warehouse": "IN-BLR-01", "unit_price": 119.00},
    "RM-KIT-003": {"stock_code": "RM-KIT-003", "description": "SMARTBREW PRO BLENDER", "in_stock": 0, "warehouse": "IN-BLR-01", "unit_price": 149.50, "restock_eta": "2026-12-08"}
}


def lookup_order_status(invoice_no: str) -> dict:
    clean_id = str(invoice_no).strip().lstrip("#").upper()
    record = ONLINE_RETAIL_ORDERS.get(clean_id)
    if not record:
        return {
            "found": False,
            "invoice_no": clean_id,
            "message": f"No order found matching InvoiceNo '{clean_id}'. Verify the 6-digit invoice number."
        }
    return {"found": True, **record}


def check_inventory_stock(product_query: str) -> dict:
    q = str(product_query).strip().upper()
    if q in ONLINE_RETAIL_INVENTORY:
        item = ONLINE_RETAIL_INVENTORY[q]
        return {"found": True, "availability": "In Stock" if item["in_stock"] > 0 else "Out of Stock", **item}

    q_words = [w for w in q.replace("-", " ").split() if len(w) > 2]
    best_match = None
    best_hits = 0
    for item in ONLINE_RETAIL_INVENTORY.values():
        desc_upper = item["description"].upper()
        hits = sum(1 for w in q_words if w in desc_upper)
        if hits > best_hits:
            best_hits = hits
            best_match = item

    if best_match and best_hits > 0:
        return {
            "found": True,
            "availability": "In Stock" if best_match["in_stock"] > 0 else "Out of Stock",
            **best_match
        }

    return {
        "found": False,
        "query": product_query,
        "message": f"No catalog SKU found matching '{product_query}'."
    }


def get_langchain_tools() -> list:
    try:
        from langchain_core.tools import StructuredTool
        return [
            StructuredTool.from_function(
                func=lookup_order_status,
                name="lookup_order_status",
                description="Check order status, shipping carrier, and items using an Online Retail II InvoiceNo (e.g., 536365, 536370, 536381)."
            ),
            StructuredTool.from_function(
                func=check_inventory_stock,
                name="check_inventory_stock",
                description="Check warehouse stock quantity, availability, and restock ETA by StockCode (e.g., 85123A, RM-AUD-001) or product name."
            )
        ]
    except Exception:
        return []


OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Retrieve order status, carrier tracking, and purchased items for an Online Retail II invoice number.",
            "parameters": {
                "type": "object",
                "properties": {
                    "invoice_no": {"type": "string", "description": "The Online Retail II invoice number, e.g. '536370'."}
                },
                "required": ["invoice_no"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_inventory_stock",
            "description": "Check live inventory count, warehouse location, and restock ETA for a product StockCode or product name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_query": {"type": "string", "description": "StockCode (e.g. 'RM-AUD-001', '85123A') or product description."}
                },
                "required": ["product_query"]
            }
        }
    }
]
