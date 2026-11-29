"use client";

import type { Product } from "@/lib/types";
import { Icon } from "@/components/Icon";

type Props = {
  product: Product;
  saved: boolean;
  onAdd: (product: Product) => void;
  onToggleSaved: (sku: string) => void;
  onOpen: (product: Product) => void;
};

export function ProductCard({ product, saved, onAdd, onToggleSaved, onOpen }: Props) {
  return (
    <article className="product-card">
      <div
        className="product-visual"
        role="img"
        aria-label={product.title}
        style={{ backgroundImage: `linear-gradient(180deg, transparent 72%, rgba(0,0,0,.2)), url("${product.image_url}")` }}
      >
        {product.badge && <span className="product-badge">{product.badge}</span>}
        <button
          className={`icon-button save-button${saved ? " is-saved" : ""}`}
          onClick={() => onToggleSaved(product.sku)}
          aria-label={saved ? `Remove ${product.title} from saved items` : `Save ${product.title}`}
          type="button"
        >
          <Icon name="heart" size={18} />
        </button>
      </div>
      <div className="product-details">
        <div className="product-brand">{product.brand}</div>
        <button className="product-title" type="button" onClick={() => onOpen(product)}>
          {product.title}
        </button>
        <div className="rating-line">
          <span className="stars" aria-label={`${product.rating} out of 5 stars`}>★★★★★</span>
          <span className="rating-value">{product.rating.toFixed(1)}</span>
          <span className="review-count">({product.reviews.toLocaleString()})</span>
        </div>
        <div className="price-line">
          <span className="currency">₹</span>
          <span className="price">{product.price.toLocaleString("en-IN")}</span>
          {product.discount_percent > 0 && (
            <span className="discount">{product.discount_percent}% off</span>
          )}
        </div>
        {product.original_price > product.price && (
          <div className="original-price">M.R.P.: <s>₹{product.original_price.toLocaleString("en-IN")}</s></div>
        )}
        <div className="delivery-copy">FREE delivery <strong>tomorrow</strong></div>
        <button
          className="button button-yellow add-button"
          onClick={() => onAdd(product)}
          disabled={product.stock < 1}
          type="button"
        >
          {product.stock ? "Add to cart" : "Out of stock"}
        </button>
      </div>
    </article>
  );
}
