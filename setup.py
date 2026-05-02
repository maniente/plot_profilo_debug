from setuptools import setup

package_name = 'plot_profilo_debug'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Tu',
    maintainer_email='tuo@email.com',
    description='Tool di visualizzazione real-time per profili',
    license='TODO: License declaration',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'realtime_plotter = plot_profilo_debug.realtime_plotter:main'
        ],
    },
)