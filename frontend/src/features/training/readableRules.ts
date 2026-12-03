import { sigmoidOrientation } from "./sigmoidMembership.ts";
import type { ResearchFNF } from "../../api";

/** Lossless text view of the inspected learned parameters; no direction or causality inferred. */
export function readableRules(structure: ResearchFNF, russian: boolean): string {
  const w = (en:string,ru:string)=>russian?ru:en;
  const out=[`RuFLEX · ${w("Learned fuzzy rules","Обученные нечёткие правила")}`,`Run: ${structure.run_id}`,`Model SHA-256: ${structure.model_artifact_sha256}`,`Activity: ${structure.role}, n=${structure.row_count}`,`Rule generation: ${structure.rule_generation_mode}`,w("Structural parameters; native model coordinates. Activity is not causal influence.","Структурные параметры в координатах модели. Активность не доказывает причинное влияние."),structure.scientific_note];
  for(const layer of structure.layers){
    out.push("",`${w("Layer","Слой")}: ${layer.name} (${layer.role}) · ${layer.rule_count} ${w("rules","правил")}`,`${w("Outputs","Выходы")}: ${layer.output_names.join(", ")}`);
    for(const v of layer.variables){
      out.push(`${w("Membership","Принадлежность")} ${v.name} · ${v.kind} · ${JSON.stringify({terms:v.terms,centers:v.centers,spreads:v.spreads,widths:v.widths,slopes:v.slopes})}`);
      if(v.kind==="SigmoidMembership" && v.centers && v.slopes){
        out.push(`  mu(x) = 1 / (1 + exp(-a*(x-c))); ${w("working range","рабочий диапазон")}: ${JSON.stringify(v.working_range)}`);
        v.terms.forEach((term,j)=>out.push(`  ${term}: c=${v.centers![j]}, a=${v.slopes![j]} (${sigmoidOrientation(v.slopes![j],russian)})`));
      }
    }
    for(const rule of layer.rules){
      out.push(`${w("Rule","Правило")} ${rule.index+1}: ${rule.name}`,
        `  ${w("IF","ЕСЛИ")} ${rule.antecedents.map(a=>`${a.variable} ${w("is","есть")} ${a.term}`).join(w(" AND "," И ")) || w("unconditional","безусловно")}`,
        `  ${w("THEN · consequent parameters","ТО · параметры заключения")}: ${JSON.stringify(rule.consequent)}`,
        `  ${w("Gate","Активация")}: ${rule.gate_probability}; ${w("mean normalized weight","средний нормированный вес")}: ${rule.mean_normalized_weight}; ${w("dominant count","доминирует")}: ${rule.dominant_count}/${structure.row_count}`);
    }
  }
  return out.join("\n")+"\n";
}
