from glob import glob

from setuptools import setup

package_name = "thermal_depth_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.py")),
        ("share/" + package_name + "/rviz", glob("rviz/*.rviz")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Thermal-to-depth dataset simulation for ROS 2 / RViz2",
    license="MIT",
    entry_points={
        "console_scripts": [
            "sim_node = thermal_depth_sim.sim_node:main",
        ],
    },
)
