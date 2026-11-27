import os
from glob import glob

from setuptools import find_packages, setup

pkg = 'pam_sim'
setup(
    name=pkg, version='0.1.0', packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + pkg]),
        ('share/' + pkg, ['package.xml']),
        ('share/' + pkg + '/launch', glob('launch/*.py')),
        ('share/' + pkg + '/config', glob('config/*')),
        ('share/' + pkg + '/urdf', glob('urdf/*')),
    ] + [('share/' + pkg + '/' + d, [f for f in glob(d + '/*') if os.path.isfile(f)])
         for d in sorted({os.path.dirname(f) for f in glob('models/**/*', recursive=True)})],
    install_requires=['setuptools'], zip_safe=True, license='Apache-2.0',
    entry_points={'console_scripts': [
        'director = pam_sim.director:main',
        'route_follower = pam_sim.route_follower:main',
        'evaluator = pam_sim.evaluator:main',
    ]},
)
