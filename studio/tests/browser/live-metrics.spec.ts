import {expect,test} from "@playwright/test";
import {parseDocument,stringify} from "yaml";
import {apiAction,applyYaml,loadStudio,observe,openRun,reviewRun} from "./helpers";

test("real batch loss charts render multiple samples and retain the finalized history on reconnect",async({page},testInfo)=>{
  test.setTimeout(240000); // Real CPU epochs plus configuration/reconnect must fit the same test budget.
  const failures:string[]=[];page.on("pageerror",error=>failures.push(error.message));
  await loadStudio(page);
  await page.locator(".welcome").getByRole("button",{name:"Choose a recipe",exact:true}).click();
  await page.getByLabel("Discovered scenario").selectOption("synthetic-linear-ae-multiclass");
  await apiAction(page,"/scenarios/synthetic-linear-ae-multiclass/resolve",()=>page.getByRole("button",{name:"Resolve recipe",exact:true}).click());
  await expect(page.getByRole("dialog")).toBeHidden({timeout:30000});
  await page.getByRole("button",{name:"YAML",exact:true}).click();
  const config=parseDocument(await page.getByLabel("Scenario YAML").inputValue()).toJS();
  const source=config.data.source ?? config.data.datasets[0].source;
  source.params.num_samples=2048;source.params.feature_shape=[8];
  config.data.input_shapes.features=[8];
  config.pipeline.stages.Encoder[0].component.params.hidden_dims=[8];
  config.pipeline.stages.Decoder[0].component.params.hidden_dims=[8];
  config.pipeline.stages.Decoder[0].component.params.output_dim=8;
  config.training.max_epochs=3;config.training.batch_size=16;
  config.training.accelerator="cpu";config.training.devices=1;
  config.training.metric_keys=["accuracy","f1"];config.evaluation.algorithms=[];
  await page.getByLabel("Scenario YAML").fill(stringify(config));
  await applyYaml(page);
  await expect(page.getByRole("status")).toContainText("YAML applied",{timeout:30000});
  await page.getByRole("button",{name:"Close YAML",exact:true}).click();
  await openRun(page);
  await reviewRun(page);
  await expect(page.getByRole("button",{name:"Run on Local",exact:true})).toBeEnabled();
  await apiAction(page,"/train",()=>page.getByRole("button",{name:"Run on Local",exact:true}).click(),{status:202});
  const loss=page.locator(".metric").filter({has:page.locator("span",{hasText:/^train\/loss$/})});
  await expect(page.locator(".status-grid")).toContainText("succeeded",{timeout:180000});
  // The first browser paint can include the entire history on a fast run.
  await expect(loss.locator(".training-series polyline")).toHaveAttribute("points",/\S+ \S+/);
  await expect(loss).toContainText("Optimizer step");
  for(const key of ["val/accuracy","val/f1","test/accuracy","test/f1"]){
    await expect(page.locator(".metric").filter({has:page.locator("span",{hasText:key})})).toBeVisible();
  }
  const identity=await page.getByLabel("Observed operation").inputValue();
  const retained=await loss.locator("svg").getAttribute("aria-label");
  await loadStudio(page,()=>page.reload());await page.getByRole("button",{name:"Runs",exact:true}).click();
  await observe(page,identity);
  await expect(loss.locator("svg")).toHaveAttribute("aria-label",retained!,{timeout:30000});
  await page.setViewportSize({width:390,height:844});
  await page.screenshot({path:testInfo.outputPath("metric-charts-mobile.png"),fullPage:true});
  expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  expect(failures).toEqual([]);
});
