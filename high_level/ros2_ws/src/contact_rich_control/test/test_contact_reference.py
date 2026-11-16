import unittest
from types import SimpleNamespace

import numpy as np

from common.common_drake import ContactTrackReferenceRequest, ContactTrackReferenceResponse
from ddp.ddp_solver import get_tracking_objectives


class ContactReferenceTest(unittest.TestCase):
    def test_penetrating_contact_does_not_reverse_averaged_normal(self):
        request = ContactTrackReferenceRequest()
        request.finger_to_geom_name_map = {'index': 'finger'}
        options = SimpleNamespace(T_ctrl=2, contact_request=request,
                                  contact_response=ContactTrackReferenceResponse())
        normal = np.array([[0., 1., 0.]])
        simulators = []
        for distance in [.01, -.02]:
            simulators.append(SimpleNamespace(
                get_points_Ac=lambda: np.array([[.1, .06, .2]]),
                get_f_Ac=lambda: np.zeros((1, 6)),
                get_Nhat=lambda distance=distance: distance*normal,
                get_sdists=lambda distance=distance: np.array([distance]),
                get_geom_names_Bc=lambda: ['finger']))
        get_tracking_objectives(options, simulators)
        np.testing.assert_allclose(options.contact_response.n_obj_W[:,0],
                                   [[0., .01, 0.], [0., .02, 0.]])
        np.testing.assert_allclose(options.contact_response.p_ACa_A[:,0],
                                   [[.1, .06, .2], [.1, .06, .2]])


if __name__ == '__main__':
    unittest.main()
