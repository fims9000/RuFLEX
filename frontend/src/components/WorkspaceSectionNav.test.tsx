import "@testing-library/jest-dom/vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { WorkspaceSectionNav } from "./WorkspaceSectionNav";

it("navigates within mounted forms without opening closed evidence or changing drafts", () => {
  render(<><WorkspaceSectionNav items={[{id:"draft",label:"Draft"},{id:"locked",label:"Locked"}]}/><section id="draft" tabIndex={-1}><input aria-label="draft" defaultValue="saved"/></section><details id="locked" tabIndex={-1}><summary>Locked gate</summary><button>Run</button></details></>);
  const target = document.getElementById("locked") as HTMLDetailsElement;
  const scroll = vi.fn();
  Object.defineProperty(target,"scrollIntoView",{value:scroll});
  fireEvent.change(screen.getByLabelText("draft"),{target:{value:"unsaved edit"}});
  fireEvent.click(screen.getByRole("link",{name:"Locked"}));
  expect(scroll).toHaveBeenCalledOnce();
  expect(target).toHaveFocus();
  expect(target.open).toBe(false);
  expect(screen.getByLabelText("draft")).toHaveValue("unsaved edit");
});
