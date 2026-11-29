"use client";

import {
  createContext, useCallback, useContext, useEffect, useMemo, useState, useSyncExternalStore,
} from "react";
import type { CartItem, DemoOrder, Product } from "@/lib/types";

type StoreContextValue = {
  cart: CartItem[];
  wishlist: string[];
  orders: DemoOrder[];
  hydrated: boolean;
  cartCount: number;
  subtotal: number;
  addToCart: (product: Product, quantity?: number) => void;
  setQuantity: (sku: string, quantity: number) => void;
  removeFromCart: (sku: string) => void;
  clearCart: () => void;
  toggleWishlist: (sku: string) => void;
  placeDemoOrder: (total?: number) => DemoOrder | null;
};

const CART_KEY = "zentromart-cart-v1";
const WISHLIST_KEY = "zentromart-wishlist-v1";
const ORDERS_KEY = "zentromart-orders-v1";
const StoreContext = createContext<StoreContextValue | null>(null);

function subscribeHydration() {
  return () => {};
}

function getHydrationSnapshot() {
  return true;
}

function getServerHydrationSnapshot() {
  return false;
}

function readStorage<T>(key: string, fallback: T): T {
  try {
    const value = window.localStorage.getItem(key);
    return value ? (JSON.parse(value) as T) : fallback;
  } catch {
    return fallback;
  }
}

export function CartProvider({ children }: { children: React.ReactNode }) {
  const hydrated = useSyncExternalStore(
    subscribeHydration,
    getHydrationSnapshot,
    getServerHydrationSnapshot,
  );
  const [cart, setCart] = useState<CartItem[]>(() =>
    typeof window === "undefined" ? [] : readStorage<CartItem[]>(CART_KEY, []));
  const [wishlist, setWishlist] = useState<string[]>(() =>
    typeof window === "undefined" ? [] : readStorage<string[]>(WISHLIST_KEY, []));
  const [orders, setOrders] = useState<DemoOrder[]>(() =>
    typeof window === "undefined" ? [] : readStorage<DemoOrder[]>(ORDERS_KEY, []));

  useEffect(() => {
    if (!hydrated) return;
    window.localStorage.setItem(CART_KEY, JSON.stringify(cart));
    window.localStorage.setItem(WISHLIST_KEY, JSON.stringify(wishlist));
    window.localStorage.setItem(ORDERS_KEY, JSON.stringify(orders));
  }, [cart, wishlist, orders, hydrated]);

  const addToCart = useCallback((product: Product, quantity = 1) => {
    setCart((items) => {
      const current = items.find((item) => item.product.sku === product.sku);
      if (current) {
        return items.map((item) =>
          item.product.sku === product.sku
            ? { ...item, quantity: Math.min(product.stock, item.quantity + quantity) }
            : item,
        );
      }
      return [...items, { product, quantity: Math.min(product.stock, Math.max(1, quantity)) }];
    });
  }, []);

  const setQuantity = useCallback((sku: string, quantity: number) => {
    setCart((items) =>
      items
        .map((item) =>
          item.product.sku === sku
            ? { ...item, quantity: Math.min(item.product.stock, Math.max(0, quantity)) }
            : item,
        )
        .filter((item) => item.quantity > 0),
    );
  }, []);

  const removeFromCart = useCallback((sku: string) => {
    setCart((items) => items.filter((item) => item.product.sku !== sku));
  }, []);

  const clearCart = useCallback(() => setCart([]), []);

  const toggleWishlist = useCallback((sku: string) => {
    setWishlist((items) => items.includes(sku) ? items.filter((item) => item !== sku) : [...items, sku]);
  }, []);

  const placeDemoOrder = useCallback((total?: number) => {
    if (!cart.length) return null;
    const order: DemoOrder = {
      id: `ZM-${Date.now().toString().slice(-8)}`,
      created_at: new Date().toISOString(),
      total: total ?? cart.reduce((amount, item) => amount + item.product.price * item.quantity, 0),
      items: cart,
    };
    setOrders((items) => [order, ...items].slice(0, 20));
    setCart([]);
    return order;
  }, [cart]);

  const value = useMemo(() => ({
    cart,
    wishlist,
    orders,
    hydrated,
    cartCount: cart.reduce((total, item) => total + item.quantity, 0),
    subtotal: cart.reduce((total, item) => total + item.product.price * item.quantity, 0),
    addToCart,
    setQuantity,
    removeFromCart,
    clearCart,
    toggleWishlist,
    placeDemoOrder,
  }), [cart, wishlist, orders, hydrated, addToCart, setQuantity, removeFromCart,
      clearCart, toggleWishlist, placeDemoOrder]);

  return <StoreContext.Provider value={value}>{children}</StoreContext.Provider>;
}

export function useStore() {
  const context = useContext(StoreContext);
  if (!context) throw new Error("useStore must be used inside CartProvider.");
  return context;
}
