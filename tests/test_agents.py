import os
import sys
import unittest

# Ensure project root is importable and a dummy key exists for offline test runs
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("GROQ_API_KEY", "test_key_for_unit_tests")

from agents import hydro_brain, route_start, sensor_agent


class TestHydroGuardAgents(unittest.TestCase):
    def test_route_start_chooses_sensor_for_emergency(self):
        state = {"simulated_location": "Valve A and Valve B"}
        self.assertEqual(route_start(state), "sensor")

    def test_route_start_chooses_predictive_for_grid_audit(self):
        state = {"grid_data": "Valve A to Valve B | Age: 31 yrs"}
        self.assertEqual(route_start(state), "predictive")

    def test_wider_pipe_loses_more_water_and_money(self):
        small_pipe_state = {
            "simulated_location": "Madhapur Sector 4",
            "pipe_type": "PVC",
            "pipe_width_mm": 150,
            "pipe_age_years": 8,
            "measured_pressure_bar": 2.5,
            "measured_flow_lpm": 200.0,
        }
        wide_pipe_state = {
            "simulated_location": "Main Reservoir to Valve A",
            "pipe_type": "Cast Iron",
            "pipe_width_mm": 900,
            "pipe_age_years": 30,
            "measured_pressure_bar": 2.5,
            "measured_flow_lpm": 200.0,
        }

        small_res = sensor_agent(small_pipe_state)
        wide_res = sensor_agent(wide_pipe_state)

        self.assertGreater(wide_res["calculated_loss_lpm"], small_res["calculated_loss_lpm"])
        self.assertGreater(wide_res["estimated_nrw_loss_inr"], small_res["estimated_nrw_loss_inr"])

    def test_severity_classification_urgent_vs_high(self):
        minor_leak = sensor_agent(
            {
                "pipe_width_mm": 150,
                "measured_pressure_bar": 4.2,
                "measured_flow_lpm": 250.0,
            }
        )
        major_burst = sensor_agent(
            {
                "pipe_width_mm": 600,
                "measured_pressure_bar": 1.9,
                "measured_flow_lpm": 850.0,
            }
        )

        self.assertEqual(minor_leak["severity_level"], "HIGH")
        self.assertEqual(major_burst["severity_level"], "URGENT")

    def test_human_approval_guardrail_enabled(self):
        self.assertIn("dispatch", hydro_brain.interrupt_before_nodes)


if __name__ == "__main__":
    unittest.main()