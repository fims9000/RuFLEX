import { describe, expect, it } from "vitest";
import { sigmoidMembership, sigmoidOrientation } from "./sigmoidMembership";
import { readableRules } from "./readableRules";
import type { ResearchFNF } from "../../api";

describe("trained Sigmoid inspector", () => {
  it("uses the actual signed slope, including reversed and constant terms", () => {
    for (const x of [-1e6,-2,0,2,1e6]) {
      expect(sigmoidMembership(x,3,0)+sigmoidMembership(x,-3,0)).toBeCloseTo(1,14);
      expect(sigmoidMembership(x,0,0)).toBe(.5);
    }
    expect(sigmoidMembership(2,3,0)).toBeGreaterThan(.5);
    expect(sigmoidMembership(2,-3,0)).toBeLessThan(.5);
    expect(sigmoidOrientation(-2,true)).toBe("убывающая");
    expect(sigmoidOrientation(0,false)).toBe("constant");
  });
  it("exports the saved orientation instead of guessing from term names", () => {
    const value:ResearchFNF={run_id:"r",model_artifact_sha256:"sha",role:"VALIDATION",row_count:2,rule_generation_mode:"prototype",scientific_note:"",trained_config:{},membership_kind:"sigmoid",layers:[{name:"feature",role:"feature",variables:[{name:"x",kind:"SigmoidMembership",terms:["low","high"],centers:[.23,-.14],slopes:[1.7,-2.3],working_range:[-2,2]}],covered:[],missing:[],rule_count:0,output_names:[],rules:[]}]};
    const en=readableRules(value,false),ru=readableRules(value,true);
    expect(en).toContain("low: c=0.23, a=1.7 (increasing)");
    expect(en).toContain("high: c=-0.14, a=-2.3 (decreasing)");
    expect(ru).toContain("a=1.7 (возрастающая)");
    expect(en).toContain("working range: [-2,2]");
  });
});
