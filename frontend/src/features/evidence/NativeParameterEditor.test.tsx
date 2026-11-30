import "@testing-library/jest-dom/vitest";
import {act, cleanup, fireEvent, render, screen, waitFor} from "@testing-library/react";
import {afterEach, expect, it, vi} from "vitest";
import {studioApi} from "../../api";
import {NativeParameterEditor} from "./NativeParameterEditor";

const hash = "a".repeat(64), structure = "b".repeat(64);
const binding = {source_run_id: "run", revision_id: null, parent_model_sha256: hash,
  structure_sha256: structure, preprocessing_sha256: hash, bounds_sha256: hash};
const raw = {decimal: "0", bits: "00000000"}, negative = {decimal: "-0", bits: "80000000"};
const tensor = {key: "decision_layer.rule_bias", dtype: "torch.float32", shape: [1,1],
  axes: [{kind: "rule", labels: ["r1"]}, {kind: "output", labels: ["target"]}], transform: "identity",
  coordinate_space: "hidden_concepts", values: [{index: [0,0], raw, effective: raw}]};
const spec = {schema_version: 1, binding, bounds: [], normalization_mode: "standard", tensors: [tensor]};
const props = {session: "s", runId: "run", revision: null, modelSha: hash, preprocessingSha: hash, readOnly: true};
const action = (name: string) => document.querySelector(`[data-ruflex-action='native_edit.${name}']`) as HTMLInputElement;
function open() {fireEvent.click(screen.getByText("Native parameter draft"));}
afterEach(() => {cleanup(); vi.restoreAllMocks();});
async function prepare() {
  vi.spyOn(studioApi, "nativeParameterSpec").mockResolvedValue(spec as never);
  const view = render(<NativeParameterEditor {...props}/>);
  open();
  await waitFor(() => expect(action("value")).toBeInTheDocument());
  fireEvent.change(action("value"), {target: {value: "-0"}});
  fireEvent.click(action("add"));
  return view;
}

it("submits decimal text and exact old bits once, preview-only even in read-only mode", async () => {
  const result = {preview_only: true, binding, bounds: [], changed_count: 1,
    changes: [{tensor_key: tensor.key, index: [0,0], expected_before: raw.bits, value: "-0",
      raw_before: raw, raw_after: negative, effective_before: raw, effective_after: negative, changed: true}]};
  const preview = vi.spyOn(studioApi, "previewNativeParameters").mockResolvedValue(result as never);
  await prepare();
  act(() => {fireEvent.click(action("preview")); fireEvent.click(action("preview"));});
  expect(preview).toHaveBeenCalledTimes(1);
  expect(preview).toHaveBeenCalledWith("s", "run", {binding, edits: [
    {tensor_key: tensor.key, index: [0,0], expected_before: raw.bits, value: "-0"}]});
  expect(await screen.findByTestId("native-edit-result")).toHaveTextContent("80000000");
  fireEvent.change(action("value"), {target: {value: "0.125"}});
  expect(screen.queryByTestId("native-edit-result")).toBeNull();
});

it.each(["session","runId","revision"] as const)("drops pending preview and draft on %s change", async field => {
  let release!: (v: unknown) => void;
  vi.spyOn(studioApi, "previewNativeParameters").mockImplementation(() => new Promise(r => {release = r as never;}));
  const view = await prepare();
  fireEvent.click(action("preview"));
  view.rerender(<NativeParameterEditor {...props} {...{[field]: "changed"}}/>);
  await act(async () => release({preview_only: true, binding, changes: [], bounds: [], changed_count: 0}));
  expect(screen.queryByTestId("native-edit-result")).toBeNull();
  expect(action("preview")).toBeNull();
});

it("rejects a response with another source SHA and lets the reviewer correct a draft", async () => {
  vi.spyOn(studioApi, "previewNativeParameters").mockResolvedValue({preview_only: true,
    binding: {...binding, parent_model_sha256: structure}, changes: []} as never);
  await prepare();
  fireEvent.click(action("preview"));
  await screen.findByRole("alert");
  expect(screen.queryByTestId("native-edit-result")).toBeNull();
  fireEvent.click(action("remove"));
  expect(action("preview")).toBeDisabled();
});

it("discards a late specification after switching to a different artifact", async () => {
  let stale!: (v: typeof spec) => void;
  const selected = {...spec, binding: {...binding, parent_model_sha256: structure}};
  vi.spyOn(studioApi, "nativeParameterSpec")
    .mockImplementationOnce(() => new Promise(r => {stale = r as never;}))
    .mockResolvedValueOnce(selected as never);
  const view = render(<NativeParameterEditor {...props}/>);
  open();
  view.rerender(<NativeParameterEditor {...props} modelSha={structure}/>);
  open();
  await waitFor(() => expect(action("value")).toBeInTheDocument());
  await act(async () => stale(spec));
  expect(screen.getByTestId("native-parameter-editor")).toHaveTextContent(structure);
  expect(screen.getByTestId("native-parameter-editor")).not.toHaveTextContent(hash);
  expect(screen.queryByRole("alert")).toBeNull();
});

it("keeps a newer draft when an earlier preview fails after editing", async () => {
  let fail!: (reason: Error) => void;
  vi.spyOn(studioApi, "previewNativeParameters").mockImplementation(() => new Promise((_r, reject) => {fail = reject;}));
  await prepare();
  fireEvent.click(action("preview"));
  fireEvent.change(action("value"), {target: {value: "0.125"}});
  fireEvent.click(action("add"));
  await act(async () => fail(new Error("stale response")));
  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.queryByTestId("native-edit-result")).toBeNull();
  expect(action("preview")).toBeEnabled();
  expect(screen.getByRole("list")).toHaveTextContent("0.125");
});

it("rejects a rounded preview even when input and output collapse to the same JS Number", async () => {
  const decimal = "0.1250000000000000000001";
  const rounded = {decimal: "0.125", bits: "3e000000"};
  vi.spyOn(studioApi, "previewNativeParameters").mockResolvedValue({preview_only: true, binding, bounds: [],
    changed_count: 1, changes: [{tensor_key: tensor.key, index: [0,0], expected_before: raw.bits, value: decimal,
      raw_before: raw, raw_after: rounded, effective_before: raw, effective_after: rounded, changed: true}]} as never);
  await prepare();
  fireEvent.change(action("value"), {target: {value: decimal}});
  fireEvent.click(action("add"));
  fireEvent.click(action("preview"));
  await screen.findByRole("alert");
  expect(screen.queryByTestId("native-edit-result")).toBeNull();
});

it("accepts equivalent exact exponent notation and reports a no-op", async () => {
  const zeroText = "+0.00e+17";
  vi.spyOn(studioApi, "previewNativeParameters").mockResolvedValue({preview_only: true, binding, bounds: [],
    changed_count: 0, changes: [{tensor_key: tensor.key, index: [0,0], expected_before: raw.bits, value: zeroText,
      raw_before: raw, raw_after: raw, effective_before: raw, effective_after: raw, changed: false}]} as never);
  await prepare();
  fireEvent.change(action("value"), {target: {value: zeroText}});
  fireEvent.click(action("add"));
  fireEvent.click(action("preview"));
  expect(await screen.findByTestId("native-edit-result")).toHaveTextContent("No change in stored bits.");
});

it("requires explicit consent to replace an inexact decimal and a second preview", async () => {
  const {ProductApiError} = await import("../../api");
  const nearest = {decimal: "0.100000001490116119384765625", bits:"3dcccccd"};
  const error = new ProductApiError({code:"VALIDATION_FAILED",status:422,detail:{message:"Not exact",suggestion:{
    tensor_key:tensor.key,index:[0,0],value:"0.1",nearest}}});
  const preview = vi.spyOn(studioApi, "previewNativeParameters").mockRejectedValue(error);
  await prepare();
  fireEvent.change(action("value"), {target:{value:"0.1"}});
  fireEvent.click(action("add"));
  fireEvent.click(action("preview"));
  await screen.findByRole("alert");
  expect(action("nearest")).toBeEnabled();
  expect(screen.getByRole("list")).toHaveTextContent("→ 0.1");
  fireEvent.click(action("nearest"));
  expect(screen.getByRole("list")).toHaveTextContent(nearest.decimal);
  expect(preview).toHaveBeenCalledTimes(1);
  fireEvent.click(action("preview"));
  expect(preview.mock.calls[1][2].edits[0].value).toBe(nearest.decimal);
  expect(action("commit")).toBeNull();
});
