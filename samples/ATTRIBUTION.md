# Sample data and demo credits

The two previews are simulated views of [AI Habitat Test Scenes](https://huggingface.co/datasets/ai-habitat/habitat_test_scenes), distributed by AI Habitat under [Creative Commons Attribution–NonCommercial 4.0 International](https://creativecommons.org/licenses/by-nc/4.0/). Retain the credits and source terms when sharing these scene-derived materials. The project's MIT license covers the original code only.

- **Castle** uses `skokloster-castle.glb`, based on [The King's Hall](https://sketchfab.com/3d-models/the-king-s-hall-d18155613363445b9b68c0c67196d98d) by Skokloster Castle (Skoklosters slott).
- **Apartment** uses `apartment_1.glb` from the same Habitat distribution. The dataset card credits the [Replica dataset](https://github.com/facebookresearch/Replica-Dataset) for the apartment scan.
- **Objects** come from Habitat's `habitat_example_objects_0.2`, which adapts the [Yale–CMU–Berkeley Object and Model Set](https://ycb-benchmarks.s3.amazonaws.com/index.html). The scenes use a can, a skillet and Cheez-It boxes.

The project added objects, scripted their positions and camera motion, and rendered RGB-D views in Habitat-Sim. The sample archive includes the resulting frames, poses, event labels, selected candidate annotations, SAM 2.1 masks and CLIP crop features. The figures and video use selected crops, brightness adjustments, object-colored voxel projections, annotations and state overlays. Original scene meshes, object models and model weights are excluded.
