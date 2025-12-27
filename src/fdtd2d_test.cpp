#include"fdtd2d_test.h"

    FDTD_2d_tmz::FDTD_2d_tmz(int Nx,int Ny,double m_size ): Nx(Nx),Ny(Ny),dx(m_size),dy(m_size)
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
        double FDTD_2d_tmz::get_ez(int i, int j) const {
         return Ez[idx(i, j)];
}
        void FDTD_2d_tmz::set_source(int i, int j, double val) {
            Ez[idx(i, j)] = val;
    }

       
            void FDTD_2d_tmz::update(){
                #pragma omp parallel for 
                for (int j=0;j< Ny-1;j++)
                {
                    for( int i=0;i<Nx-1;i++)
                    {   
                        int id= idx(i,j);
                        int id_up=idx(i,j+1);
                        
                        int id_right=idx(i+1,j);
     
                        Hx[id]-=Ch*(Ez[id_up]-Ez[id]);
                        Hy[id]+=Ch*(Ez[id_right]-Ez[id]);
                                            
                    }


                }

                #pragma omp parallel for
              for (int j=1;j< Ny-1;j++)
                {
                    for( int i=1;i<Nx-1;i++)
                    {   
                        int id= idx(i,j);
                 
                        int id_down=idx(i,j-1);
               
                        int id_left=idx(i-1,j);
                       Ez[id]+=Ce*((Hy[id]-Hy[id_left])-(Hx[id]-Hx[id_down]));

                    }


                }
                   
                            

            }
        

  