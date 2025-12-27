#include<iostream>
#include<vector>
#include<cmath>
#include<chrono>
//#include<opencv2/opencv.hpp>

const double C0=299892458.0;
const double MU0=4.0*M_PI*1e-7;
const double EPS0 =8.8541878e-12;

const double Z0 = sqrt(MU0 / EPS0); 

class FDTD_2d_tmz{
public :
        int Nx , Ny;
        double dx,dy;
        double dt;
        std::vector<double>Ez;
        std::vector<double>Hx;
        std::vector<double>Hy;

    FDTD_2d_tmz(int Nx,int Ny,double m_size ): Nx(Nx),Ny(Ny),dx(m_size),dy(m_size)
    {
        size_t total_cells=Nx*Ny;
        Ez.resize(total_cells,0.0);
        Hx.resize(total_cells,0.0);
        Hy.resize(total_cells,0.0);

        dt=dx/(C0*sqrt(2.0))*0.99;         
        Ch=dt/(MU0*dx);
        Ce=dt/(EPS0*dx);

        std::cout<<"初始化完成 ："<<Nx<<"x"<<Ny<<std::endl;
        std::cout<<"时间步长"<<dt<<"s"<<std::endl;


        }

        inline int idx(int x, int y)const {return y*Nx+x;}

            void update(int step){
                #pragma omp parallel for 
                for (int j=0;j< Ny-1;j++)
                {
                    for( int i=0;i<Nx-1;i++)
                    {   
                        int id= idx(i,j);
                        int id_up=idx(i,j+1);
                        int id_down=idx(i,j);
                        int id_right=idx(i+1,j);
                        int id_left=idx(i,j);
                        Hx[id]-=Ch*(Ez[id_up]-Ez[id_down]);
                        Hy[id]+=Ch*(Ez[id_right]-Ez[id_left]);
                                            
                    }


                }

                #pragma omp parallel for
                for (int j=1;j< Ny-1;j++)
                {
                    for( int i=1;i<Nx-1;i++)
                    {     
                        int id= idx(i,j);
                        int id_up=idx(i,j);
                        int id_down=idx(i,j-1);
                        int id_right=idx(i,j);
                        int id_left=idx(i-1,j);
                       Ez[id]+=Ce*((Hy[id_right]-Hy[id_left])-(Hx[id_up]-Hx[id_down]));

                    }


                }
                    double freq = 5.0e9; 
                    double val = sin(2.0 * M_PI * freq * (step * dt));
                    Ez[idx(Nx/2,Ny/2)]+=val;
                            

            }
            private:
                    
            double Ch;
            double Ce;

    };
        

    int main()
    {

         int W = 400; 
    int H = 400; 
    double res = 1e-3; // 1mm

    FDTD_2d_tmz sim(W, H, res);

    std::cout << "开始仿真..." << std::endl;
    auto start =std::chrono::high_resolution_clock::now();
     for (int t = 0; t < 10000; ++t) {
        sim.update(t);}
        auto end=std::chrono::high_resolution_clock::now();
      std::chrono::duration<double> diff = end - start;
       std::cout << "Time: " << diff.count() << " s" << std::endl;
        return 0;
    }



