/* Video URLs use Cloudflare. Poster paths are relative to index.html. */
window.experimentCatalog = (() => {
  const mediaBase = "https://media.thu-irml.com/ijrr26_inhand_jyp/";
  const environment = "real_experiments/Environment-Constrained Manipulation";
  const prehensile = "real_experiments/Prehensile In-Hand Manipulation";
  const trials = (folder, prefix, count, firstFile = 0) =>
    Array.from({ length: count }, (_, i) => ({
      src: `${folder}/${prefix}${i + firstFile}.mp4`,
      caption: `Trial ${i}`
    }));

  const catalog = {
    environment: [
      {
        id: "open-box", title: "Open Box",
        description: "Open four boxes with different geometries by coordinating finger motion and contact transitions, despite differences between the real lids and the simplified planning model.",
        videos: ["a", "b", "c", "d"].map((box) => ({
          src: `${environment}/open_box/open_box_${box}.mp4`, caption: `Box ${box.toUpperCase()}`
        }))
      },
      {
        id: "open-door", title: "Open Door",
        description: "Turn the door handle by 180° to align the notch with the latch, then pull the door open. Online replanning recovers from human disturbances during manipulation.",
        videos: trials(`${environment}/open_door`, "open_door_", 4, 1)
      },
      {
        id: "rotate-card", title: "Rotate Card",
        description: "Rotate a paper card by 180° on the table through repeated finger gaiting, while adapting to disturbances and keeping the card near its target position.",
        videos: trials(`${environment}/rotate_card`, "rotate_card_", 6, 1)
      },
      {
        id: "slide-board", title: "Slide Board",
        description: "Translate the board along its long edge using coordinated finger gaiting, with tactile feedback supporting contact recovery under external disturbances.",
        videos: trials(`${environment}/slide_board`, "slide_board_", 3, 1)
      },
      {
        id: "rotate-valve", title: "Rotate Valve",
        description: "Continuously rotate a valve with automatically generated finger gaiting. This long-horizon demonstration uses spherical fingertips in a modified setup, with zero contact forces assumed in place of tactile measurements.",
        videos: [{ src: `${environment}/rotate_valve/rotate_valve_1.mp4`, caption: null }]
      }
    ],
    prehensile: [
      {
        id: "in-grasp", title: "In-Grasp Manipulation",
        experiments: [
          {
            id: "position-reaching", title: "3D Position Reaching",
            description: "Reach six 3D target positions through rolling contacts while maintaining a secure grasp and regulating the contact forces of the three contacting fingers.",
            videos: trials(`${prehensile}/In-Grasp Manipulation/3D Position Reaching`, "pos_", 6)
          },
          {
            id: "pose-tracking", title: "6D Pose Tracking",
            description: "Track six full-pose targets, coordinating object translation and orientation with contact-force regulation while the object remains grasped within the hand.",
            videos: trials(`${prehensile}/In-Grasp Manipulation/6D Pose Tracking`, "pose_", 6)
          }
        ]
      },
      {
        id: "on-palm", title: "On-Palm Rotation",
        experiments: [
          {
            id: "continuous-rotation", title: "Continuous Rotation",
            description: "Continuously rotate the cylinder through repeated contact breaking, re-establishment, and finger relocation. Tactile-informed force regulation helps maintain force balance throughout finger gaiting.",
            videos: trials(`${prehensile}/On-Palm Rotation/Continuous Rotation`, "trial_", 5)
          },
          {
            id: "rotation-disturbance", title: "Rotation with Disturbance",
            description: "Rotate a cylinder on the palm under external disturbances, coordinating object motion and contact forces as contacts change.",
            videos: [{
              src: `${prehensile}/On-Palm Rotation/Rotation with Disturbance/cylinder.mp4`,
              caption: "Trial 0", object: "Cylinder", asset: "rotation-disturbance-1"
            }]
          }
        ]
      },
      {
        id: "cube-rotation", title: "Cube Rotation",
        description: "Rotate a cube through coordinated finger gaiting. The non-smooth object geometry makes contact transitions more challenging.",
        videos: [{
          src: `${prehensile}/On-Palm Rotation/Rotation with Disturbance/cube.mp4`,
          caption: "Trial 0", object: "Cube", asset: "rotation-disturbance-0"
        }]
      }
    ]
  };
  const ratios = {
    "open-box": "2 / 3", "open-door": "2 / 1", "rotate-card": "2 / 1",
    "slide-board": "113 / 64", "rotate-valve": "32 / 9",
    "position-reaching": "2 / 1", "pose-tracking": "2 / 1",
    "continuous-rotation": "3 / 4", "rotation-disturbance": "3 / 4", "cube-rotation": "1 / 1"
  };
  [...catalog.environment, ...catalog.prehensile.flatMap((category) => category.experiments || [category])].forEach((experiment) => {
    experiment.ratio = ratios[experiment.id];
    experiment.videos.forEach((video, index) => {
      video.src = new URL(video.src, mediaBase).href;
      const asset = video.asset || `${experiment.id}-${index}`;
      video.poster = `assets/posters/${asset}.jpg`;
    });
  });
  return catalog;
})();
