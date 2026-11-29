import { Storefront } from "@/components/Storefront";
import { CartProvider } from "@/store/CartProvider";

export default function Home() {
  return (
    <CartProvider>
      <Storefront />
    </CartProvider>
  );
}
