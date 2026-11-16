/* Video URLs use Cloudflare. Poster paths are relative to index.html.
   Conclusions preserve the emphasis from the supplied reference images. */
window.simulationCatalog = (() => {
  const comparison = "https://media.thu-irml.com/ijrr26_inhand_jyp/simulation_benchmark/comparison_with_other_methods";
  const robustness = "https://media.thu-irml.com/ijrr26_inhand_jyp/simulation_benchmark/manipulation_robustness";
  const poster = (name) => `assets/simulation-posters/${name.toLowerCase()}.jpg`;

  return [
    {
      id: "comparison", title: "Comparison with Other Methods",
      benchmarks: [
        {
          id: "mjpc-ilqg", title: "MJPC & iLQG",
          src: `${comparison}/Comparison_MJPC_ILQG.mp4`,
          poster: poster("Comparison_MJPC_ILQG"),
          conclusionsHtml: `
            <p>Our method achieves the most <strong class="conclusion-positive">precise</strong> and <strong class="conclusion-positive">robust</strong> performance, with <strong class="conclusion-positive">inaccurate model</strong>.</p>
            <p>MJPC succeeds with only <strong class="conclusion-negative">accurate model</strong>, but exhibits <strong class="conclusion-negative">lower precision</strong> and <strong class="conclusion-negative">large joint accelerations</strong>.</p>
            <p>iLQG fails without <strong class="conclusion-negative">smoothing the gradients</strong>.</p>`
        },
        {
          id: "contact-implicit", title: "Other Contact-Implicit Methods",
          src: `${comparison}/Comparison_Other_Contact_Implicit_Method.mp4`,
          poster: poster("Comparison_Other_Contact_Implicit_Method"),
          conclusionsHtml: `
            <p>Our method achieves the most <strong class="conclusion-positive">precise</strong> and <strong class="conclusion-positive">robust</strong> performance, with <strong class="conclusion-positive">inaccurate model</strong>.</p>
            <p>Our framework demonstrates <strong class="conclusion-positive">more natural finger-gaiting behavior</strong>—a potential advantage to avoid extra manual regrasping.</p>
            <p>Modeling errors can not be completely mitigated through advanced optimization or contact modeling, <strong class="conclusion-positive">necessitating tactile incorporation</strong>:</p>
            <ul>
              <li>Pang et al. alleviates the force-at-a-distance effect through trajectory optimization, but <strong class="conclusion-negative">residual modeling error remains</strong>, resulting in slightly worse performance (only planning results are shown).</li>
              <li>Jin et al. achieves comparable success rate to ours, but has lower accuracy, since it <strong class="conclusion-negative">introduces additional approximation effects</strong> for differentiability.</li>
            </ul>`
        },
        {
          id: "contact-tracking", title: "Contact Tracking Ablation",
          src: `${comparison}/Comparison_Ablation_Contact_Tracking.mp4`,
          poster: poster("Comparison_Ablation_Contact_Tracking"),
          conclusionsHtml: `
            <p>The proposed framework Ours (2<sup>nd</sup>) achieves the most <strong class="conclusion-positive">precise</strong> and <strong class="conclusion-positive">robust</strong> performance, with <strong class="conclusion-positive">inaccurate model</strong>.</p>
            <p>The ablation Ours (2<sup>nd</sup>, openloop) fails with <strong class="conclusion-negative">insufficient contact force</strong> in the absence of contact tracking.</p>`
        }
      ]
    },
    {
      id: "robustness", title: "Manipulation Robustness",
      benchmarks: [
        {
          id: "modeling-errors", title: "Modeling Errors",
          src: `${robustness}/Performance_Under_Modeling_Errors.mp4`,
          poster: poster("Performance_Under_Modeling_Errors")
        },
        {
          id: "noisy-observations", title: "Noisy Observations",
          src: `${robustness}/Performance_Under_Noisy_Observations.mp4`,
          poster: poster("Performance_Under_Noisy_Observations")
        }
      ]
    }
  ];
})();
