from glob import glob

from setuptools import find_packages, setup

pkg = 'physical_ai_module'
setup(
    name=pkg,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + pkg]),
        ('share/' + pkg, ['package.xml']),
        ('share/' + pkg + '/launch', glob('launch/*.py')),
        ('share/' + pkg + '/config', glob('config/*.yaml')),
        ('share/' + pkg + '/models', glob('models/*.onnx')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    description='LiDAR + camera go / stop / avoid module',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'physical_ai_node = physical_ai_module.node:main',
        'line_driver = physical_ai_module.line_driver:main',
    ]},
)
