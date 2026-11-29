export type Product = {
  sku: string;
  title: string;
  brand: string;
  category: string;
  category_label: string;
  return_category: string;
  price: number;
  original_price: number;
  discount_percent: number;
  rating: number;
  reviews: number;
  badge: string;
  stock: number;
  description: string;
  image_url: string;
  fulfilled_by: string;
  assured: boolean;
  warranty_months: number;
};

export type CartItem = {
  product: Product;
  quantity: number;
};

export type DemoOrder = {
  id: string;
  created_at: string;
  total: number;
  items: CartItem[];
};

export type ChatReply = {
  text: string;
  decision: string;
  evidence: string[];
  products: Product[];
};
