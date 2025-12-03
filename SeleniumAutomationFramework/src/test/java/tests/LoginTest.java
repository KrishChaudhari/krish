package tests;

import org.openqa.selenium.Alert;
import pages.HomePage;
import pages.LoginPage;
import config.ConfigReader;
import utils.ExcelUtils;
import base.BaseTest;

public class LoginTest extends BaseTest {

    public static void main(String[] args) {
        LoginTest login = new LoginTest();
        login.setUp("LoginTest");

        try {
            HomePage homePage = new HomePage(login.driver);
            homePage.clickSignIn();
            login.test.info("Clicked Sign In");

            LoginPage loginPage = new LoginPage(login.driver);
            loginPage.clickLogin();
            login.test.info("Clicked Login button");

            String expectedAlert = ConfigReader.getProperty("expectedLoginAlert");
            Alert alert = login.driver.switchTo().alert();
            String actualAlert = alert.getText();

            String result;
            if (actualAlert.trim().contains(expectedAlert)) {
                result = "PASS";
                alert.accept();
            } else {
                result = "FAIL";
                alert.accept();
                login.captureFailure("LoginTest_Failure");
            }

            String testCaseId = "TC_Login_01";

            
            String resultLine = "TestCaseID=" + testCaseId + "\n"
                    + "Username=\n"
                    + "Password=\n"
                    + "ExpectedAlert=" + expectedAlert + "\n"
                    + "ActualAlert=" + actualAlert + "\n"
                    + "Result=" + result;

            
            System.out.println(resultLine);

           
            if ("PASS".equals(result)) {
                login.test.pass(resultLine);
            } else {
                login.test.fail(resultLine);
            }

            
            ExcelUtils.writeLoginResult(
                1, testCaseId, "", "", expectedAlert, actualAlert, result
            );

        } catch (Exception e) {
            login.test.fail("Exception occurred: " + e.getMessage());
            login.captureFailure("LoginTest_Exception");
        } finally {
            login.tearDown();
        }
    }
}
