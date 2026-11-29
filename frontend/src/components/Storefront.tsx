"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ChatWidget } from "@/components/ChatWidget";
import { Icon } from "@/components/Icon";
import { getVoiceAvailability } from "@/lib/api";
import { useStore } from "@/store/CartProvider";
import type { DemoOrder, Product } from "@/lib/types";

type Panel = "cart" | "checkout" | "orders" | null;
const formatPrice = (amount: number) => `₹${amount.toLocaleString("en-IN")}`;

export function Storefront() {
  const {
    cart, wishlist, orders, hydrated, cartCount, subtotal,
    addToCart, setQuantity, removeFromCart, toggleWishlist, placeDemoOrder,
  } = useStore();
  const [panel, setPanel] = useState<Panel>(null);
  const [selectedProduct, setSelectedProduct] = useState<Product | null>(null);
  const [voiceAvailability, setVoiceAvailability] = useState({ stt: false, tts: false });
  const [toast, setToast] = useState("");
  const [completedOrder, setCompletedOrder] = useState<DemoOrder | null>(null);

  useEffect(() => {
    void getVoiceAvailability().then(setVoiceAvailability);
  }, []);

  useEffect(() => {
    if (!toast) return;
    const timeout = window.setTimeout(() => setToast(""), 2600);
    return () => window.clearTimeout(timeout);
  }, [toast]);

  function addProduct(product: Product) {
    addToCart(product);
    setToast(`${product.title} added to your cart`);
  }

  function openPanel(nextPanel: Panel) {
    setCompletedOrder(null);
    setPanel(nextPanel);
  }

  function finishDemoOrder() {
    const order = placeDemoOrder(subtotal);
    if (!order) return;
    setCompletedOrder(order);
    setPanel("orders");
  }

  return (
    <div className="storefront-shell assistant-shell">
      <header className="assistant-topbar">
        <Link className="brand-lockup" href="/" aria-label="ZentroMart home">
          <span className="brand-mark">z</span>
          <span className="brand-name">zentro<span>mart</span><small>shop intentionally</small></span>
        </Link>
        <div className="assistant-topbar-actions">
          <button className="topbar-action" type="button" onClick={() => openPanel("orders")}>
            <Icon name="bag" size={18} /><span>Orders</span>
          </button>
          <button className="topbar-action cart-topbar-action" type="button" onClick={() => openPanel("cart")}>
            <span className="topbar-cart-count">{hydrated ? cartCount : 0}</span>
            <Icon name="cart" size={20} /><span>Cart</span>
          </button>
        </div>
      </header>

      <main className="chat-home">
        <ChatWidget
          onAdd={addProduct}
          onOpenProduct={setSelectedProduct}
          voiceAvailability={voiceAvailability}
        />
      </main>

      {toast && <div className="toast" role="status"><Icon name="check" size={17} /> {toast}</div>}

      {panel && (
        <div className="modal-backdrop" onMouseDown={(event) => {
          if (event.target === event.currentTarget) {
            setPanel(null);
            setCompletedOrder(null);
          }
        }}>
          <section className="store-modal side-panel" role="dialog" aria-modal="true" aria-labelledby="panel-title">
            <header className="modal-header">
              <div>
                <span className="eyebrow">YOUR ZENTROMART</span>
                <h2 id="panel-title">
                  {completedOrder ? "Demo order placed" : panel === "cart" ? "Your cart" : panel === "orders" ? "Your orders" : "Review your order"}
                </h2>
              </div>
              <button className="icon-button" type="button" onClick={() => {
                setPanel(null);
                setCompletedOrder(null);
              }} aria-label="Close panel"><Icon name="close" /></button>
            </header>

            {panel === "orders" ? (
              <div className="orders-content">
                {completedOrder && (
                  <div className="order-success">
                    <span className="success-mark"><Icon name="check" size={28} /></span>
                    <h3>Receipt saved on this device.</h3>
                    <p>Order <strong>{completedOrder.id}</strong> · {formatPrice(completedOrder.total)}</p>
                    <small>No payment was taken and nothing will be shipped.</small>
                  </div>
                )}
                {orders.filter((order) => order.id !== completedOrder?.id).length ? orders
                  .filter((order) => order.id !== completedOrder?.id).map((order) => (
                  <article className="order-card" key={order.id}>
                    <div className="order-meta"><strong>{order.id}</strong><span>{new Date(order.created_at).toLocaleDateString()}</span></div>
                    <div>{order.items.map((item) => `${item.product.title} × ${item.quantity}`).join(", ")}</div>
                    <b>{formatPrice(order.total)}</b>
                    <small>Demo order only · no payment or delivery is processed.</small>
                  </article>
                )) : !completedOrder && (
                  <div className="empty-state compact">
                    <Icon name="bag" /><h3>No orders yet</h3><p>Your demo receipts will appear here.</p>
                  </div>
                )}
              </div>
            ) : panel === "checkout" ? (
              <div className="checkout-content">
                <div className="demo-checkout-note">
                  <Icon name="spark" size={18} />
                  <span>This demo collects no address or payment details.</span>
                </div>
                <div className="checkout-items">
                  {cart.map((item) => (
                    <div key={item.product.sku}>
                      <span>{item.product.title} × {item.quantity}</span>
                      <strong>{formatPrice(item.product.price * item.quantity)}</strong>
                    </div>
                  ))}
                </div>
                <div className="checkout-total"><span>Demo total</span><strong>{formatPrice(subtotal)}</strong></div>
                <button className="button button-yellow full-width place-order" type="button"
                  disabled={!cart.length} onClick={finishDemoOrder}>
                  Confirm demo order <Icon name="arrow" size={17} />
                </button>
                <p className="secure-note">Nothing is charged. The receipt stays in this browser.</p>
              </div>
            ) : (
              <div className="cart-content">
                {!cart.length ? (
                  <div className="empty-state compact">
                    <Icon name="cart" /><h3>Your cart is empty</h3><p>Only add an item you came here to find.</p>
                  </div>
                ) : (
                  <>
                    <div className="cart-items">
                      {cart.map((item) => (
                        <article className="cart-item" key={item.product.sku}>
                          <div className="cart-item-image" style={{ backgroundImage: `url("${item.product.image_url}")` }}
                            role="img" aria-label={item.product.title} />
                          <div className="cart-item-copy">
                            <strong>{item.product.title}</strong>
                            <span>{formatPrice(item.product.price)}</span>
                            <small>{item.product.stock > 0 ? "In stock" : "Out of stock"}</small>
                            <div className="quantity-control">
                              <button type="button" onClick={() => setQuantity(item.product.sku, item.quantity - 1)}
                                aria-label="Decrease quantity"><Icon name="minus" size={14} /></button>
                              <span>{item.quantity}</span>
                              <button type="button" onClick={() => setQuantity(item.product.sku, item.quantity + 1)}
                                aria-label="Increase quantity"><Icon name="plus" size={14} /></button>
                              <button className="remove-item" type="button" onClick={() => removeFromCart(item.product.sku)}>Remove</button>
                            </div>
                          </div>
                        </article>
                      ))}
                    </div>
                    <div className="cart-summary summary-total"><span>Demo total</span><strong>{formatPrice(subtotal)}</strong></div>
                    <button className="button button-yellow full-width" type="button" onClick={() => setPanel("checkout")}>
                      Review demo order <Icon name="arrow" size={17} />
                    </button>
                    <p className="secure-note">No real payment is collected.</p>
                  </>
                )}
              </div>
            )}
          </section>
        </div>
      )}

      {selectedProduct && (
        <div className="modal-backdrop" onMouseDown={(event) => {
          if (event.target === event.currentTarget) setSelectedProduct(null);
        }}>
          <section className="store-modal product-modal" role="dialog" aria-modal="true" aria-labelledby="product-modal-title">
            <button className="icon-button modal-close-float" type="button" onClick={() => setSelectedProduct(null)}
              aria-label="Close product details"><Icon name="close" /></button>
            <div className="product-modal-image" style={{ backgroundImage: `url("${selectedProduct.image_url}")` }}
              role="img" aria-label={selectedProduct.title}>
              {selectedProduct.badge && <span className="product-badge">{selectedProduct.badge}</span>}
            </div>
            <div className="product-modal-copy">
              <span className="eyebrow">{selectedProduct.brand} · {selectedProduct.category_label}</span>
              <h2 id="product-modal-title">{selectedProduct.title}</h2>
              <div className="rating-line">
                <span className="stars">★★★★★</span><span>{selectedProduct.rating.toFixed(1)}</span>
                <span className="review-count">{selectedProduct.reviews.toLocaleString()} ratings</span>
              </div>
              <div className="modal-price"><span className="discount">−{selectedProduct.discount_percent}%</span>
                <strong>{formatPrice(selectedProduct.price)}</strong></div>
              <div className="original-price">M.R.P.: <s>{formatPrice(selectedProduct.original_price)}</s></div>
              <p>{selectedProduct.description}</p>
              <div className="product-facts">
                <div><span>Availability</span><strong>{selectedProduct.stock > 0 ? "In stock" : "Out of stock"}</strong></div>
                <div><span>Sold by</span><strong>{selectedProduct.fulfilled_by}</strong></div>
                <div><span>Warranty</span><strong>{selectedProduct.warranty_months ? `${selectedProduct.warranty_months} months` : "See listing"}</strong></div>
              </div>
              <button className="button button-yellow full-width" type="button" disabled={!selectedProduct.stock}
                onClick={() => { addProduct(selectedProduct); setSelectedProduct(null); }}>
                Add to cart <Icon name="cart" size={17} />
              </button>
              <button className={`save-detail${wishlist.includes(selectedProduct.sku) ? " active" : ""}`}
                type="button" onClick={() => toggleWishlist(selectedProduct.sku)}>
                <Icon name="heart" size={17} />
                {wishlist.includes(selectedProduct.sku) ? "Saved for later" : "Save for later"}
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
