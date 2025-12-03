package tests;

import base.BaseTest;
import com.aventstack.extentreports.Status;
import org.apache.log4j.Logger;
import org.testng.Assert;
import org.testng.annotations.DataProvider;
import org.testng.annotations.Test;
import pages.HomeLoanPage;
import utils.ExcelUtils;
import utils.RetryAnalyzer;

import java.util.*;

public class HomeLoanTest extends BaseTest {
    private static final Logger log = Logger.getLogger(HomeLoanTest.class);

    @DataProvider(name = "homeLoanData")
    public Object[][] homeLoanData() {
        List<Map<String,String>> rows = ExcelUtils.getAllRows("HomeLoan");
        Object[][] data = new Object[rows.size()][1];
        for (int i = 0; i < rows.size(); i++) {
            data[i][0] = rows.get(i);
        }
        return data;
    }

    @Test(dataProvider = "homeLoanData", retryAnalyzer = RetryAnalyzer.class)
    public void testHomeLoan(Map<String, String> data) {
        try {
            HomeLoanPage homeLoan = new HomeLoanPage(driver);
            log.info("Opening Home Loan Calculator");
            homeLoan.openHomeLoanTab();

            // ✅ Excel input via DataProvider
            homeLoan.setLoanAmount(data.get("LoanAmount"));
            homeLoan.setLoanInterest(data.get("Interest Rate"));
            homeLoan.setLoanTenure(data.get("Tenure"));
           
           
            homeLoan.scrollToYear2026();
            homeLoan.clickYear2025(); 
  
            String[] values = homeLoan.FirstMonthRow2025();
            log.info("Extracted Principal=" + values[0] + ", Interest=" + values[1]);

            // ✅ Excel output
            ExcelUtils.writeResult("HomeLoan", 1, values[0], values[1]);

            test.log(Status.PASS, "Home Loan -> Principal: " + values[0] + " | Interest: " + values[1]);

        } catch (Exception e) {
            test.log(Status.FAIL, "Home Loan Test Failed: " + e.getMessage());
            log.error("Home Loan Test Failed", e);
            Assert.fail("Home Loan Test Failed", e);
        }
    }
}
