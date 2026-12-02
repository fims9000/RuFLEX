/** Native sigmoid in saved model coordinates. Signed slope is never inferred from the label. */
export function sigmoidMembership(x: number, slope: number, center: number): number {
  const z=slope*(x-center);
  if(z>=0) return 1/(1+Math.exp(-z));
  const e=Math.exp(z); return e/(1+e);
}
export function sigmoidOrientation(slope:number, russian:boolean):string {
  return slope>0?(russian?"возрастающая":"increasing"):slope<0?(russian?"убывающая":"decreasing"):(russian?"постоянная":"constant");
}
