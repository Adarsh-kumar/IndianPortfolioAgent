const inr = new Intl.NumberFormat("en-IN", { maximumFractionDigits: 0 });
const inr2 = new Intl.NumberFormat("en-IN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

export const money = (n: number) => `₹${inr.format(Math.round(n))}`;
export const price = (n: number) => `₹${inr2.format(n)}`;
export const signedMoney = (n: number) => `${n < 0 ? "−" : "+"}₹${inr.format(Math.abs(Math.round(n)))}`;
export const signedPct = (n: number) => `${n < 0 ? "−" : "+"}${Math.abs(n).toFixed(1)}%`;
export const qty = (n: number) => inr.format(n);

/** Gains and losses are never colour-only: the sign is always printed too. */
export const tone = (n: number) =>
  n < 0 ? "text-red-700 dark:text-red-400" : n > 0 ? "text-emerald-700 dark:text-emerald-400" : "text-stone-500";
