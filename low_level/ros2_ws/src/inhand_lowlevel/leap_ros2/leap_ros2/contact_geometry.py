"""Surface points and normals in the manipulated object's body frame."""
import os

import numpy as np
import yaml
from pydrake.geometry import GeometryInstance, ProximityProperties, SceneGraph, Sphere
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph
from pydrake.multibody.tree import BodyIndex
from pydrake.systems.framework import DiagramBuilder


class ObjectSurface:
    def __init__(self, geometries):
        self.scene_graph = SceneGraph()
        source = self.scene_graph.RegisterSource('contact_surface')
        self.num_geometries = len(geometries)
        for i, (pose, shape) in enumerate(geometries):
            geometry = GeometryInstance(pose, shape.Clone(), 'surface_%d' % i)
            geometry.set_proximity_properties(ProximityProperties())
            self.scene_graph.RegisterAnchoredGeometry(source, geometry)
        self.context = self.scene_graph.CreateDefaultContext()
        self.query = self.scene_graph.get_query_output_port().Eval(self.context)

    @classmethod
    def from_model(cls, model_url, models_root, object_link):
        with open(model_url) as stream:
            objects = yaml.safe_load(stream)['objects']
        builder = DiagramBuilder()
        plant, scene_graph = AddMultibodyPlantSceneGraph(builder, time_step=0.)
        parser = Parser(plant, scene_graph)
        parser.package_map().Add('quasistatic_simulator', models_root)
        for obj in objects:
            path = obj['file']
            if path.startswith('package://'):
                package, relative = path[len('package://'):].split('/', 1)
                path = os.path.join(parser.package_map().GetPath(package), relative)
            elif not os.path.isabs(path):
                path = os.path.join(os.path.dirname(model_url), path)
            model, = parser.AddModels(file_name=path)
            plant.RenameModelInstance(model, obj['name'])
        plant.Finalize()
        if object_link:
            body = plant.GetBodyByName(object_link)
        else:
            bodies = [plant.get_body(BodyIndex(i)) for i in range(1, plant.num_bodies())]
            bodies = [b for b in bodies if plant.GetCollisionGeometriesForBody(b)]
            if len(bodies) != 1:
                raise ValueError('object_link is required for objects with multiple collision bodies')
            body = bodies[0]
        inspector = scene_graph.model_inspector()
        geometries = [(inspector.GetPoseInFrame(g), inspector.GetShape(g))
                      for g in plant.GetCollisionGeometriesForBody(body)]
        if not geometries:
            raise ValueError('The manipulated object has no collision geometry')
        return cls(geometries)

    def project(self, point):
        """Return a nearest surface point and its outward normal, or None."""
        if not np.isfinite(point).all():
            return None
        distances = self.query.ComputeSignedDistanceToPoint(point)
        if not distances or len(distances) != self.num_geometries:
            raise ValueError('Object geometry does not support signed distance to point')
        nearest = min(distances, key=lambda item: abs(item.distance))
        inspector = self.scene_graph.model_inspector()
        pose = inspector.GetPoseInFrame(nearest.id_G)
        shape = inspector.GetShape(nearest.id_G)
        # At the center of a sphere every surface point is equally near;
        # do not let the query's arbitrary axis become a force-control direction.
        if isinstance(shape, Sphere) and np.linalg.norm(point-pose.translation()) < 1e-9:
            return None
        normal = np.asarray(nearest.grad_W)
        length = np.linalg.norm(normal)
        if not np.isfinite(length) or length < 1e-8:
            return None
        return pose.multiply(nearest.p_GN), normal / length
